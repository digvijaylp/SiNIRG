#!/usr/bin/env python3
"""Non-interacting replica (NIR) all-atom implicit-solvent molecular dynamics
for CLN025 (2RVD.pdb) using Amber14SB + GBn2 with periodic boundary
conditions disabled (NoCutoff).

Key features:
- Places replicas on a 3D spatial grid (--spacing, default 5.0 nm) so replicas
  start well-separated in vacuum/implicit solvent.
- Isolates all pairwise non-bonded, Generalized Born (GB), and nonpolar
  SASA terms per replica using a per-particle `rep` parameter and OpenMM's
  `select(step(0.5 - abs(rep1 - rep2)), ..., 0.0)` expression masking.
- Records DCD, HDF5 (coordinates + velocities), StateDataReporter CSV, and
  combined GB / SASA energy time series.
- Decomposes trajectories in parallel across CPU workers into per-replica
  PE, GB, SASA, KE, and Temp files, and checks energy conservation.
"""

import argparse
import csv
import math
from pathlib import Path
import numpy as np
from tqdm import tqdm, trange
from joblib import Parallel, delayed
import openmm as mm
from openmm import app, unit
import mdtraj as md
import h5py

DT_PS = 0.002  # Integration time step in picoseconds (2 fs)
R_GAS = 0.008314462618  # Ideal gas constant in kJ / (mol * K)


def copy_tabulated_function(func):
    """Clone or reconstruct an OpenMM tabulated function safely.

    Some tabulated functions in GB XML definitions (such as Discrete2DFunction)
    do not implement `.clone()` directly, so we reconstruct them from their
    underlying parameter arrays.
    """
    if hasattr(func, "clone"):
        return func.clone()
    if isinstance(func, mm.Discrete2DFunction):
        xsize, ysize, values = func.getFunctionParameters()
        return mm.Discrete2DFunction(xsize, ysize, values)
    if isinstance(func, mm.Discrete1DFunction):
        values = func.getFunctionParameters()
        return mm.Discrete1DFunction(values)
    if isinstance(func, mm.Continuous1DFunction):
        values, min_x, max_x = func.getFunctionParameters()
        return mm.Continuous1DFunction(values, min_x, max_x)
    if isinstance(func, mm.Continuous2DFunction):
        xsize, ysize, values, min_x, max_x, min_y, max_y = func.getFunctionParameters()
        return mm.Continuous2DFunction(xsize, ysize, values, min_x, max_x, min_y, max_y)
    raise TypeError(f"Unsupported tabulated function type: {type(func).__name__}")


def _mask_expression_with_rep_select(expr: str) -> str:
    """Wrap the return expression of a pairwise OpenMM custom expression in a
    replica-isolation `select(...)` guard.

    In OpenMM custom expressions separated by `;`, the first clause is the
    returned value and subsequent clauses define local subexpressions. Only the
    leading return expression is wrapped so local `var = ...` assignments stay
    valid syntax. `step(0.5 - abs(rep1 - rep2))` equals 1 when `rep1 == rep2`
    and 0 for any cross-replica pair (`|rep1 - rep2| >= 1`).
    """
    if ";" in expr:
        parts = expr.split(";")
        main_expr = parts[0].strip()
        rest = ";".join(parts[1:])
        masked_main = f"select(step(0.5 - abs(rep1 - rep2)), ({main_expr}), 0.0)"
        return f"{masked_main};{rest}"
    return f"select(step(0.5 - abs(rep1 - rep2)), ({expr}), 0.0)"


def build_sasa_force(topology: app.Topology, single_system: mm.System, sasa_mode: str):
    """Construct a nonpolar SASA `CustomGBForce` (ACE or LCPO surface-tension
    scaling in kJ/mol) for a single replica, or return None if `sasa_mode == "none"`.

    Pairwise burial (`burial`) uses `select(step(0.5 - abs(rep1 - rep2)), ...)`
    so atoms in different replicas never contribute to each other's burial or
    exposed surface area.
    """
    if sasa_mode == "none":
        return None

    # Surface tension coefficient gamma (kJ / (mol * nm^2)) and probe radius (nm)
    gamma_kj_nm2 = 2.268 if sasa_mode == "ACE" else 2.092
    r_probe_nm = 0.14

    sasa_gb = mm.CustomGBForce()
    sasa_gb.setNonbondedMethod(mm.CustomGBForce.NoCutoff)
    sasa_gb.addPerParticleParameter("rep")
    sasa_gb.addPerParticleParameter("radius")
    sasa_gb.addPerParticleParameter("scale")

    # Pairwise neighbor burial sum (unexcluded pairs within the same replica)
    sasa_gb.addComputedValue(
        "burial",
        "select(step(0.5 - abs(rep1 - rep2)), "
        "(scale2^3) * exp(-(r / (2.0 * (radius1 + 0.14)))^2), 0.0)",
        mm.CustomGBForce.ParticlePairNoExclusions,
    )
    # Single-particle nonpolar solvation energy from exposed area * gamma
    sasa_gb.addEnergyTerm(
        f"{gamma_kj_nm2} * 4.0 * 3.141592653589793 * ((radius + {r_probe_nm})^2) * exp(-min(burial, 4.0))",
        mm.CustomGBForce.SingleParticle,
    )

    n_atoms = single_system.getNumParticles()
    nb_force = None
    for f in single_system.getForces():
        if isinstance(f, mm.NonbondedForce):
            nb_force = f
            break

    for i, atom in enumerate(topology.atoms()):
        if nb_force is not None and i < nb_force.getNumParticles():
            _, sig, _ = nb_force.getParticleParameters(i)
            sig_nm = sig.value_in_unit(unit.nanometer)
            rad_nm = max(0.08, 0.5 * sig_nm) if sig_nm > 0.0 else 0.17
        else:
            rad_nm = 0.17
        # Hydrogens have a smaller burial weight than heavy atoms
        elem_sym = atom.element.symbol if atom.element is not None else ""
        scale_val = 0.45 if elem_sym == "H" else 0.85
        # Initial rep=0.0 on the single force; overwritten with float(r) per replica
        # during replication in `_replicate_custom_gb_like_force`.
        sasa_gb.addParticle([0.0, rad_nm, scale_val])

    assert n_atoms == sasa_gb.getNumParticles()
    return sasa_gb


def _replicate_custom_gb_like_force(
    force: mm.CustomGBForce,
    single_system: mm.System,
    n_rep: int,
    atom_index_map,
):
    """Clone a `CustomGBForce` (GBn2 or custom SASA) across `n_rep` replicas while
    enforcing intra-replica-only pair evaluation via `rep` and `select(...)`.
    """
    n_atoms = single_system.getNumParticles()
    new_gb = mm.CustomGBForce()
    new_gb.setNonbondedMethod(force.getNonbondedMethod())
    new_gb.setCutoffDistance(force.getCutoffDistance())

    existing_params = [
        force.getPerParticleParameterName(p_idx)
        for p_idx in range(force.getNumPerParticleParameters())
    ]
    has_rep_param = "rep" in existing_params
    for pname in existing_params:
        new_gb.addPerParticleParameter(pname)
    if not has_rep_param:
        new_gb.addPerParticleParameter("rep")

    for g_idx in range(force.getNumGlobalParameters()):
        new_gb.addGlobalParameter(
            force.getGlobalParameterName(g_idx),
            force.getGlobalParameterDefaultValue(g_idx),
        )
    for t_idx in range(force.getNumTabulatedFunctions()):
        name = force.getTabulatedFunctionName(t_idx)
        new_gb.addTabulatedFunction(
            name, copy_tabulated_function(force.getTabulatedFunction(t_idx))
        )

    # Mask pair-level computed values (e.g., Born sum or SASA burial)
    for term_idx in range(force.getNumComputedValues()):
        name, expr, c_type = force.getComputedValueParameters(term_idx)
        if c_type in (mm.CustomGBForce.ParticlePair, mm.CustomGBForce.ParticlePairNoExclusions):
            expr = _mask_expression_with_rep_select(expr)
        new_gb.addComputedValue(name, expr, c_type)

    # Mask pair-level energy terms while keeping SingleParticle terms intact
    for e_idx in range(force.getNumEnergyTerms()):
        expr, e_type = force.getEnergyTermParameters(e_idx)
        if e_type in (mm.CustomGBForce.ParticlePair, mm.CustomGBForce.ParticlePairNoExclusions):
            expr = _mask_expression_with_rep_select(expr)
        new_gb.addEnergyTerm(expr, e_type)

    # Stamp each replica `r` with its own `rep = float(r)` so cross-replica pairs
    # have `abs(rep1 - rep2) >= 1` and evaluate to 0.0 under `select(...)`.
    rep_idx = existing_params.index("rep") if has_rep_param else None
    for r in range(n_rep):
        for i in range(n_atoms):
            base_params = list(force.getParticleParameters(i))
            if has_rep_param:
                base_params[rep_idx] = float(r)
            else:
                base_params.append(float(r))
            new_gb.addParticle(base_params)

    # Copy intra-replica exclusions into each replica's shifted atom indices
    for ex_idx in range(force.getNumExclusions()):
        p1, p2 = force.getExclusionParticles(ex_idx)
        for r in range(n_rep):
            new_gb.addExclusion(atom_index_map[r][p1], atom_index_map[r][p2])

    return new_gb


def replicate_system_select(
    single_topology: app.Topology,
    single_positions,
    single_system: mm.System,
    n_rep: int,
    spacing_nm: float,
    extra_sasa_single_force=None,
):
    """Build a combined topology, coordinate list, and OpenMM System containing
    `n_rep` non-interacting replicas arranged on a 3D grid separated by `spacing_nm`.
    """
    n_atoms = single_system.getNumParticles()
    combined_topology = app.Topology()
    combined_system = mm.System()
    combined_positions = []

    grid_dim = math.ceil(n_rep ** (1.0 / 3.0))
    atom_index_map = []

    for r in range(n_rep):
        ix = r % grid_dim
        iy = (r // grid_dim) % grid_dim
        iz = r // (grid_dim * grid_dim)
        shift = mm.Vec3(ix * spacing_nm, iy * spacing_nm, iz * spacing_nm)

        chain_map = {}
        res_map = {}
        local_to_global = {}

        for chain in single_topology.chains():
            new_chain = combined_topology.addChain(f"{chain.id}_R{r}")
            chain_map[chain] = new_chain

        for residue in single_topology.residues():
            new_res = combined_topology.addResidue(
                residue.name,
                chain_map[residue.chain],
                id=residue.id,
                insertionCode=residue.insertionCode,
            )
            res_map[residue] = new_res

        for atom in single_topology.atoms():
            combined_topology.addAtom(
                atom.name,
                atom.element,
                res_map[atom.residue],
                id=atom.id,
            )
            g_idx = combined_system.addParticle(single_system.getParticleMass(atom.index))
            local_to_global[atom.index] = g_idx
            pos = single_positions[atom.index]
            combined_positions.append(
                mm.Vec3(
                    pos.x + shift.x,
                    pos.y + shift.y,
                    pos.z + shift.z,
                )
            )

        atom_index_map.append(local_to_global)

    # Replicate bond/angle constraints per replica
    for c_idx in range(single_system.getNumConstraints()):
        p1, p2, dist = single_system.getConstraintParameters(c_idx)
        for r in range(n_rep):
            combined_system.addConstraint(atom_index_map[r][p1], atom_index_map[r][p2], dist)

    for force in single_system.getForces():
        if isinstance(force, mm.CMMotionRemover):
            continue

        if isinstance(force, mm.HarmonicBondForce):
            new_f = mm.HarmonicBondForce()
            for b_idx in range(force.getNumBonds()):
                p1, p2, length, k = force.getBondParameters(b_idx)
                for r in range(n_rep):
                    new_f.addBond(atom_index_map[r][p1], atom_index_map[r][p2], length, k)
            combined_system.addForce(new_f)

        elif isinstance(force, mm.HarmonicAngleForce):
            new_f = mm.HarmonicAngleForce()
            for a_idx in range(force.getNumAngles()):
                p1, p2, p3, angle, k = force.getAngleParameters(a_idx)
                for r in range(n_rep):
                    new_f.addAngle(
                        atom_index_map[r][p1],
                        atom_index_map[r][p2],
                        atom_index_map[r][p3],
                        angle,
                        k,
                    )
            combined_system.addForce(new_f)

        elif isinstance(force, mm.PeriodicTorsionForce):
            new_f = mm.PeriodicTorsionForce()
            for t_idx in range(force.getNumTorsions()):
                p1, p2, p3, p4, periodicity, phase, k = force.getTorsionParameters(t_idx)
                for r in range(n_rep):
                    new_f.addTorsion(
                        atom_index_map[r][p1],
                        atom_index_map[r][p2],
                        atom_index_map[r][p3],
                        atom_index_map[r][p4],
                        periodicity,
                        phase,
                        k,
                    )
            combined_system.addForce(new_f)

        elif isinstance(force, mm.NonbondedForce):
            # Evaluate 1-2, 1-3, 1-4 exceptions via NonbondedForce (with zeroed
            # non-bonded particle parameters) and evaluate all non-excluded pairs
            # via CustomNonbondedForce guarded by `select(step(0.5 - abs(rep1 - rep2)), ...)`.
            nb_exc = mm.NonbondedForce()
            nb_exc.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
            nb_exc.setReactionFieldDielectric(force.getReactionFieldDielectric())

            cnb = mm.CustomNonbondedForce(
                "select(step(0.5 - abs(rep1 - rep2)), lj + coul, 0.0); "
                "lj = 4.0 * eps_ij * ((sigma_ij / r)^12 - (sigma_ij / r)^6); "
                "coul = 138.935456 * (charge1 * charge2) / r; "
                "sigma_ij = 0.5 * (sigma1 + sigma2); "
                "eps_ij = sqrt(epsilon1 * epsilon2)"
            )
            cnb.setNonbondedMethod(mm.CustomNonbondedForce.NoCutoff)
            cnb.addPerParticleParameter("rep")
            cnb.addPerParticleParameter("charge")
            cnb.addPerParticleParameter("sigma")
            cnb.addPerParticleParameter("epsilon")

            for r in range(n_rep):
                for i in range(n_atoms):
                    q, sig, eps = force.getParticleParameters(i)
                    q_val = q.value_in_unit(unit.elementary_charge)
                    sig_val = sig.value_in_unit(unit.nanometer)
                    eps_val = eps.value_in_unit(unit.kilojoule_per_mole)

                    nb_exc.addParticle(0.0, sig, 0.0 * unit.kilojoule_per_mole)
                    cnb.addParticle([float(r), q_val, sig_val, eps_val])

            for e_idx in range(force.getNumExceptions()):
                p1, p2, charge_prod, sig, eps = force.getExceptionParameters(e_idx)
                for r in range(n_rep):
                    g1 = atom_index_map[r][p1]
                    g2 = atom_index_map[r][p2]
                    nb_exc.addException(g1, g2, charge_prod, sig, eps)
                    cnb.addExclusion(g1, g2)

            combined_system.addForce(nb_exc)
            combined_system.addForce(cnb)

        elif isinstance(force, mm.CustomGBForce):
            new_gb = _replicate_custom_gb_like_force(force, single_system, n_rep, atom_index_map)
            combined_system.addForce(new_gb)

        else:
            new_f = force.__class__()
            combined_system.addForce(new_f)

    if extra_sasa_single_force is not None:
        replicated_sasa = _replicate_custom_gb_like_force(
            extra_sasa_single_force, single_system, n_rep, atom_index_map
        )
        combined_system.addForce(replicated_sasa)

    combined_system.addForce(mm.CMMotionRemover())
    return combined_topology, combined_positions * unit.nanometer, combined_system


def check_energy_conservation(prefix, n_rep, log_csv_path, combined_gb_path, combined_sasa_path):
    """Compare summed per-replica PE, KE, GB, and SASA time series against
    combined system logs and report total and mean absolute errors.
    """
    pe_reps = []
    ke_reps = []
    gb_reps = []
    sasa_reps = []
    for r in range(1, n_rep + 1):
        pe_reps.append(np.loadtxt(f"{prefix}_PE_rep{r:03d}.dat"))
        ke_reps.append(np.loadtxt(f"{prefix}_KE_rep{r:03d}.dat"))
        gb_reps.append(np.loadtxt(f"{prefix}_GB_rep{r:03d}.dat"))
        sasa_reps.append(np.loadtxt(f"{prefix}_SASA_rep{r:03d}.dat"))

    pe_reps = np.atleast_2d(np.float64(pe_reps))
    ke_reps = np.atleast_2d(np.float64(ke_reps))
    gb_reps = np.atleast_2d(np.float64(gb_reps))
    sasa_reps = np.atleast_2d(np.float64(sasa_reps))

    sum_pe = np.sum(pe_reps, axis=0)
    sum_ke = np.sum(ke_reps, axis=0)
    sum_gb = np.sum(gb_reps, axis=0)
    sum_sasa = np.sum(sasa_reps, axis=0)

    pe_comb = []
    ke_comb = []
    with open(log_csv_path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            pe_key = next(k for k in row.keys() if "Potential Energy" in k)
            ke_key = next(k for k in row.keys() if "Kinetic Energy" in k)
            pe_comb.append(float(row[pe_key]))
            ke_comb.append(float(row[ke_key]))

    pe_comb = np.float64(pe_comb)
    ke_comb = np.float64(ke_comb)
    gb_comb = np.float64(np.loadtxt(combined_gb_path))
    sasa_comb = np.float64(np.loadtxt(combined_sasa_path))

    n_pe = min(len(sum_pe), len(pe_comb))
    n_ke = min(len(sum_ke), len(ke_comb))
    n_gb = min(len(sum_gb), len(gb_comb))
    n_sasa = min(len(sum_sasa), len(sasa_comb))

    pe_diff = np.abs(sum_pe[:n_pe] - pe_comb[:n_pe])
    ke_diff = np.abs(sum_ke[:n_ke] - ke_comb[:n_ke])
    gb_diff = np.abs(sum_gb[:n_gb] - gb_comb[:n_gb])
    sasa_diff = np.abs(sum_sasa[:n_sasa] - sasa_comb[:n_sasa])

    print("\n--- Combined vs. Decomposed Replica Energy Checks ---")
    print(f"PE total abs error   : {np.sum(pe_diff):.6f} kJ/mol")
    print(f"PE mean abs error    : {np.mean(pe_diff):.6f} kJ/mol")
    print(f"KE total abs error   : {np.sum(ke_diff):.6f} kJ/mol")
    print(f"KE mean abs error    : {np.mean(ke_diff):.6f} kJ/mol")
    print(f"GB total abs error   : {np.sum(gb_diff):.6f} kJ/mol")
    print(f"GB mean abs error    : {np.mean(gb_diff):.6f} kJ/mol")
    print(f"SASA total abs error : {np.sum(sasa_diff):.6f} kJ/mol")
    print(f"SASA mean abs error  : {np.mean(sasa_diff):.6f} kJ/mol")


def _build_single_context(pdb_path, ff_files, solute_eps, solvent_eps, platform_name, sasa_mode):
    """Create a single-replica OpenMM System and Context for post-run energy
    evaluation, returning force group indices for GB and SASA.
    """
    pdb_1 = app.PDBFile(pdb_path)
    ff_1 = app.ForceField(*ff_files)
    sys_1 = ff_1.createSystem(
        pdb_1.topology,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        soluteDielectric=solute_eps,
        solventDielectric=solvent_eps,
    )
    sasa_1 = build_sasa_force(pdb_1.topology, sys_1, sasa_mode)
    if sasa_1 is not None:
        sys_1.addForce(sasa_1)

    # Identify GB and SASA forces by parameter signature rather than SWIG object identity
    gb_group = None
    sasa_group = None
    for idx, f in enumerate(sys_1.getForces()):
        f.setForceGroup(idx)
        if isinstance(f, mm.CustomGBForce):
            has_scale = any(
                f.getPerParticleParameterName(p) == "scale"
                for p in range(f.getNumPerParticleParameters())
            )
            if sasa_mode != "none" and has_scale:
                sasa_group = idx
            elif gb_group is None:
                gb_group = idx

    integ_1 = mm.VerletIntegrator(DT_PS * unit.picoseconds)
    if platform_name and platform_name.lower() != "auto":
        plat = mm.Platform.getPlatformByName(platform_name)
        ctx_1 = mm.Context(sys_1, integ_1, plat)
    else:
        ctx_1 = mm.Context(sys_1, integ_1)
    return sys_1, ctx_1, gb_group, sasa_group


def Evaluate_edr(XYZ, Vel, index, pdb_path, ff_files, solute_eps, solvent_eps, platform_name, prefix, sasa_mode):
    """Evaluate per-replica PE, GB, SASA, KE, and instantaneous temperature for
    a chunk of trajectory frames belonging to replica `index` (1-based).
    """
    sys_1, ctx_1, gb_group, sasa_group = _build_single_context(
        pdb_path, ff_files, solute_eps, solvent_eps, platform_name, sasa_mode
    )
    dof = 3 * sys_1.getNumParticles() - sys_1.getNumConstraints()
    # In OpenMM/MDTraj units, 1 dalton * (nm/ps)^2 == 1 kJ/mol
    masses_da = np.array([
        sys_1.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(sys_1.getNumParticles())
    ], dtype=np.float64)[:, None]

    for j in trange(XYZ.shape[0], position=2, leave=False, desc=f"Decomposing rep_{index:03d}"):
        ctx_1.setPositions(XYZ[j] * unit.nanometers)

        state = ctx_1.getState(getEnergy=True)
        pe = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        with open(f"{prefix}_PE_rep{index:03d}.dat", "a") as fE:
            fE.write(f"{pe:.6f}\n")

        if gb_group is not None:
            gb_state = ctx_1.getState(getEnergy=True, groups={gb_group})
            gb_val = gb_state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        else:
            gb_val = 0.0
        with open(f"{prefix}_GB_rep{index:03d}.dat", "a") as fGB:
            fGB.write(f"{gb_val:.6f}\n")

        if sasa_group is not None:
            sasa_state = ctx_1.getState(getEnergy=True, groups={sasa_group})
            sasa_val = sasa_state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
        else:
            sasa_val = 0.0
        with open(f"{prefix}_SASA_rep{index:03d}.dat", "a") as fSASA:
            fSASA.write(f"{sasa_val:.6f}\n")

        if Vel is not None:
            # Compute KE directly from recorded velocities in float64 to avoid
            # HBonds constraint re-projection when setting velocities on ctx_1
            v_frame = np.asarray(Vel[j], dtype=np.float64)
            ke = float(0.5 * np.sum(masses_da * (v_frame ** 2)))
            temp_k = (2.0 * ke) / (dof * R_GAS)
            with open(f"{prefix}_KE_rep{index:03d}.dat", "a") as fK, open(f"{prefix}_Temp_rep{index:03d}.dat", "a") as fT:
                fK.write(f"{ke:.6f}\n")
                fT.write(f"{temp_k:.6f}\n")

    del ctx_1, sys_1
    return 0


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--pdb", default="2RVD.pdb", help="Folded NMR structure")
parser.add_argument("--prefix", default="cln025", help="Output file prefix")
parser.add_argument("--n-rep", type=int, default=4, help="Number of non-interacting replicas")
parser.add_argument("--spacing", type=float, default=5.0, help="Grid spacing between replicas (nm)")
parser.add_argument("--ns", type=float, default=1.0, help="Production length in nanoseconds")
parser.add_argument("--temperature", type=float, default=300.0, help="Temperature (K)")
parser.add_argument("--save-ps", type=float, default=10.0, help="Save trajectory every N ps")
parser.add_argument("--seed", type=int, default=2026, help="Velocity and Langevin RNG seed")
parser.add_argument(
    "--sasa",
    choices=["none", "ACE", "LCPO"],
    default="none",
    help="Nonpolar SASA treatment (none, ACE, LCPO).",
)
parser.add_argument(
    "--platform",
    choices=["auto", "CPU", "CUDA", "OpenCL", "Reference"],
    default="auto",
    help="OpenMM compute platform",
)
parser.add_argument("--decomp-platform", default="CPU", help="Platform for per-replica energy evaluation")
parser.add_argument("--cpu", type=int, default=4, help="Number of CPU workers for per-replica decomposition")
parser.add_argument("--frames", type=int, default=2000, help="Chunk size when loading trajectory for decomposition")
args = parser.parse_args()

if args.n_rep < 1 or args.ns <= 0 or args.save_ps <= 0:
    parser.error("--n-rep must be >= 1 and --ns, --save-ps must be positive")
if not Path(args.pdb).is_file():
    parser.error(f"Cannot find {args.pdb}; download https://files.rcsb.org/download/2RVD.pdb")

ff_files = ["./ff/protein.ff14SB.xml", "./ff/gbn2.xml"]
solute_eps = 1.0
solvent_eps = 78.5

pdb = app.PDBFile(args.pdb)
ff = app.ForceField(*ff_files)

single_system = ff.createSystem(
    pdb.topology,
    nonbondedMethod=app.NoCutoff,
    constraints=app.HBonds,
    soluteDielectric=solute_eps,
    solventDielectric=solvent_eps,
)
sasa_single_force = build_sasa_force(pdb.topology, single_system, args.sasa)

topology, positions, system = replicate_system_select(
    pdb.topology,
    pdb.positions,
    single_system,
    n_rep=args.n_rep,
    spacing_nm=args.spacing,
    extra_sasa_single_force=sasa_single_force,
)

for idx, force in enumerate(system.getForces()):
    force.setForceGroup(idx)
print("OpenMM forces:")
for idx, force in enumerate(system.getForces()):
    print(f"  {idx:2d}  {type(force).__name__}")

integrator = mm.LangevinMiddleIntegrator(
    args.temperature * unit.kelvin,
    1.0 / unit.picosecond,
    DT_PS * unit.picoseconds,
)
integrator.setRandomNumberSeed(args.seed)

if args.platform == "auto":
    simulation = app.Simulation(topology, system, integrator)
else:
    platform = mm.Platform.getPlatformByName(args.platform)
    simulation = app.Simulation(topology, system, integrator, platform)

print("Selected platform:", simulation.context.getPlatform().getName())
simulation.context.setPositions(positions)
simulation.minimizeEnergy(maxIterations=1000)
state = simulation.context.getState(getPositions=True, getEnergy=True)
with open(f"{args.prefix}_minimized.pdb", "w") as fh:
    app.PDBFile.writeFile(topology, state.getPositions(), fh, keepIds=True)
print("Minimized potential:", state.getPotentialEnergy())
print("Potential energy components (kJ/mol):")
for idx, force in enumerate(system.getForces()):
    energy = simulation.context.getState(getEnergy=True, groups={idx}).getPotentialEnergy()
    val = energy.value_in_unit(unit.kilojoule_per_mole)
    print(f"  {type(force).__name__:26s} {val:14.3f}")

# Initialize thermal velocities after energy minimization
simulation.context.setVelocitiesToTemperature(args.temperature * unit.kelvin, args.seed)

nsteps = int(round(args.ns * 1000.0 / DT_PS))
trajectory_stride = max(1, int(round(args.save_ps / DT_PS)))
log_stride = max(1, int(round(10.0 / DT_PS)))  # log every 10 ps

combined_gb_group = None
combined_sasa_group = None
for idx, f in enumerate(system.getForces()):
    if isinstance(f, mm.CustomGBForce):
        has_scale = any(
            f.getPerParticleParameterName(p) == "scale"
            for p in range(f.getNumPerParticleParameters())
        )
        if args.sasa != "none" and has_scale:
            combined_sasa_group = f.getForceGroup()
        elif combined_gb_group is None:
            combined_gb_group = f.getForceGroup()

print(f"Force groups -> GB: {combined_gb_group}, SASA: {combined_sasa_group}")

combined_gb_path = f"{args.prefix}_GB_combined.dat"
combined_sasa_path = f"{args.prefix}_SASA_combined.dat"
f_gb_comb = open(combined_gb_path, "w")
f_sasa_comb = open(combined_sasa_path, "w")


class GroupEnergyReporter:
    """Custom reporter that logs the energy of a single OpenMM force group."""

    def __init__(self, file_handle, report_interval, force_group):
        self._fh = file_handle
        self._reportInterval = report_interval
        self._force_group = force_group

    def describeNextReport(self, sim):
        steps = self._reportInterval - (sim.currentStep % self._reportInterval)
        if steps == 0:
            steps = self._reportInterval
        return (steps, False, False, False, self._force_group is not None)

    def report(self, sim, state):
        if self._force_group is not None:
            g_state = sim.context.getState(getEnergy=True, groups={self._force_group})
            val = g_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        else:
            val = 0.0
        self._fh.write(f"{val:.6f}\n")


vel_h5_path = f"{args.prefix}_vel.h5"
h5_reporter = md.reporters.HDF5Reporter(
    file=vel_h5_path,
    reportInterval=trajectory_stride,
    coordinates=True,
    velocities=True,
)
simulation.reporters.append(h5_reporter)
simulation.reporters.append(GroupEnergyReporter(f_gb_comb, trajectory_stride, combined_gb_group))
simulation.reporters.append(GroupEnergyReporter(f_sasa_comb, trajectory_stride, combined_sasa_group))
simulation.reporters.append(app.DCDReporter(f"{args.prefix}.dcd", trajectory_stride))
simulation.reporters.append(
    app.StateDataReporter(
        f"{args.prefix}_log.csv",
        log_stride,
        step=True,
        time=False,
        potentialEnergy=True,
        kineticEnergy=True,
        temperature=True,
        speed=True,
        separator=",",
    )
)
simulation.reporters.append(
    app.CheckpointReporter(
        f"{args.prefix}.chk", min(nsteps, max(1, int(round(100.0 / DT_PS))))
    )
)

print(f"Simulating {args.n_rep} replicas ({system.getNumParticles()} atoms) for {args.ns:g} ns = {nsteps:,} steps at {DT_PS * 1000:.1f} fs/step")
print("Trajectory file:", f"{args.prefix}.dcd")
simulation.step(nsteps)
h5_reporter.close()
f_gb_comb.close()
f_sasa_comb.close()
simulation.saveState(f"{args.prefix}_final_state.xml")
with open(f"{args.prefix}_final.pdb", "w") as fh:
    last = simulation.context.getState(getPositions=True)
    app.PDBFile.writeFile(topology, last.getPositions(), fh, keepIds=True)
print("Finished. Use the minimized PDB as the matching topology for the dcd trajectory.")

# --- Automatic per-replica decomposition (PE, GB, SASA, KE, Temp) ---
n_atoms_single = single_system.getNumParticles()
rep_atom_indices = [(n_atoms_single * i) + np.intp(range(n_atoms_single)) for i in range(args.n_rep)]

for i in range(args.n_rep):
    open(f"{args.prefix}_PE_rep{i+1:03d}.dat", "w").close()
    open(f"{args.prefix}_GB_rep{i+1:03d}.dat", "w").close()
    open(f"{args.prefix}_SASA_rep{i+1:03d}.dat", "w").close()
    open(f"{args.prefix}_KE_rep{i+1:03d}.dat", "w").close()
    open(f"{args.prefix}_Temp_rep{i+1:03d}.dat", "w").close()

frame_start = 0
with h5py.File(vel_h5_path, "r") as h5_fin:
    has_vel = "velocities" in h5_fin
    for traj in tqdm(
        md.iterload(vel_h5_path, chunk=args.frames),
        position=0,
        desc="Decomposing trajectory chunk",
    ):
        XYZ = traj.xyz
        n_chunk = XYZ.shape[0]
        Vel = h5_fin["velocities"][frame_start : frame_start + n_chunk] if has_vel else None
        frame_start += n_chunk

        split_xyz = []
        split_vel = []
        for i in range(args.n_rep):
            atoms = rep_atom_indices[i]
            split_xyz.append(XYZ[:, atoms, :])
            split_vel.append(Vel[:, atoms, :] if Vel is not None else None)

        del XYZ, Vel
        Parallel(n_jobs=args.cpu)(
            delayed(Evaluate_edr)(
                x_data,
                v_data,
                f_index,
                args.pdb,
                ff_files,
                solute_eps,
                solvent_eps,
                args.decomp_platform,
                args.prefix,
                args.sasa,
            )
            for x_data, v_data, f_index in zip(split_xyz, split_vel, range(1, args.n_rep + 1))
        )

check_energy_conservation(
    args.prefix,
    args.n_rep,
    f"{args.prefix}_log.csv",
    combined_gb_path,
    combined_sasa_path,
)
