import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm,trange            # for checking the progress
from joblib import Parallel, delayed    # for parallelizing PE calculations
from OpenSMOG import SBM                # for calculating single copy energy
from openmm import unit                 # for units 
import mdtraj as md                     # for loading and analyzing xtc files 
import h5py                           # for loading velocities from hdf5 traj

"""
Code by  for calculating Q, Rg, Chi, energies 
from an OpenMM/OpenSMOG MD simulations with multiple 
non-interacting replicas. 

"""

# flags for input files
parser=argparse.ArgumentParser(description=\
    "Code for decomposing individual energies, Rg & Q from SiNIRG runs. ")
parser.add_argument("-gro","-s",type=str,
    help="Input single-replica .gro file. Default=opensmog.gro",
    default="opensmog.gro")
parser.add_argument("-top","-p",type=str,
    help="Input single-replica .top file. Default=opensmog.top",
    default="opensmog.top")
parser.add_argument("-xml","-x",type=str,
    help="Input single-replica .xml file. Default=opensmog.xml",
    default="opensmog.xml")
parser.add_argument("-cmap","-c",type=str,
    help="Input single-replica SuBMIT .CGcont file. Default=protCG.cont",
    default="protCG.cont")
parser.add_argument("-ngro","-ng",type=str,
    help="Input combined multiple replica .gro file (MD input).")
parser.add_argument("-xtc","-f",nargs='+',
    help="Input non-interacting-replica .xtc files (MD output). Default=None",
    default=[])
parser.add_argument("-edr","-e",nargs='+',
    help="Input non-interacting-replica combined _energies.txt files for checking energies (MD output). Default=None",
    default=[])
parser.add_argument("-n","-nrep",type=int,
    help="Number of non-interacting replicas. Default 1",default=1)


# flags for analysis
parser.add_argument("-rg","-Rg",action="store_true",
    help="Calculate Radius of gyration values. Default: False ",
    default=False)
parser.add_argument("-natQ","-natq",type=int,
   help="Calculate Q-values as (1) number or (2) fraction, Default:(0) No Q",
   default=0)
parser.add_argument("-potential","-PE",action="store_true",
    help="Calculate potential energy values. Default: False ",
    default=False)
parser.add_argument("-kinetic","-KE",action="store_true",
     help="Calculate kinetic energy and temperature values. Default: False ",
     default=False)

# flags for Q calculations
parser.add_argument("-chi","-sof_chi",type=float,
    help="Calculate Q as structure-overlap-function using cutoff values in A. Default: 0.0",default=0.0) 
parser.add_argument("-qc","-qcut",type=float,
    help="Q-scaling, cutoff=Q-scaling * native distance. Default=1.2",
    default=1.2)
parser.add_argument("-acmbins",type=int,
    help="Number of bins for contact map population files. Default=0",
    default=0)

# flags for PE calculations
parser.add_argument("-cpu",type=int,
    help="Use N CPU for energy calculation Default=4",default=4)

# other flags
parser.add_argument("-frames",type=int,
    help="Number of frames to be loaded at once. Default=20000",
    default=20000)

args=parser.parse_args()

# single copy files 
single_grofile=args.gro     # single-copy structure GRO file
single_topfile=args.top     # single-copy forcefield TOP file
single_xmlfile=args.xml     # single-copy forcefield XML file
single_cmapfile=args.cmap   # single-copy native contact cmap file

# single copy file checks
# grofile is required for loading trajectory.
assert Path(single_grofile).is_file(), 'Error. %s not found'%(single_grofile)

# get n_atoms in one structure from single-copy grofile
with open(single_grofile) as fin:
    n_atoms=int([fin.readline() for i in range(2)][-1])

if args.natQ>0:
    # contact Q calculations require single copy cmap file
    assert Path(single_cmapfile).is_file(),\
'Error. %s not found'%(single_cmapfile)
    # load contact pairs and distances (convert distances to nm)
    cmap_lines=[l.split() for l in open(single_cmapfile)
                if l.strip() and not l.lstrip().startswith(("#","@"))]
    cmap_pairs=-1+np.intp([l[1:4:2] for l in cmap_lines])
    cmap_dists=0.1*np.float64([l[5] for l in cmap_lines])
    q_cutoff=args.qc

if args.potential or args.kinetic: 
    # energy calculations require single copy forcefield top and xml files
    assert Path(single_topfile).is_file(),\
                     'Error. %s not found'%(single_topfile)
    assert Path(single_xmlfile).is_file(),\
                     'Error. %s not found'%(single_xmlfile)
    # values for creating SBM object for energy re-calculations
    T=1.0				# reduced temperature units RT
    dt=0.0005			# reduced time units 
    r_cutoff=3.0			# nm
    save_edr=True
else: save_edr=False
Vel=None

# number of non-interacting replicas in the combined gro/xtc
n_reps=args.n    
assert n_reps>=1, "Error. n must be >= 1"
             
# loading combined gro file
if args.ngro: n_grofile=args.ngro
else: 
    # if combined gro file is not given, then n=1 
    # and single copy gro file is used for loading xtc
    assert n_reps==1, "Error. n>1 and combined gro file not given as input"
    n_grofile=single_grofile
# combined.gro file necessary for loading trajectory.
assert Path(n_grofile).is_file(), 'Error. %s not found'%(n_grofile)

if args.chi>0:
    # chi cutoff for calculating Q as structure-overlap-function
    # natQ must be set to 1 or 2
    assert args.natQ>0
# initialize output file handlers for writing per replica values

if args.natQ:
    # per-replica Q values
    fQ={i:open("Q_rep%03d.dat"%(i+1),"w+") for i in range(n_reps)}

if args.potential:
    # per-replica energy values
    fE={i:open("PE_rep%03d.dat"%(i+1),"w+") for i in range(n_reps)}
    # energies might be calculated in ||. Close file-handler
    # immediately to avoid conflicts with parallel writing
    for i in range(n_reps): fE[i].close() 

if args.kinetic:
    # per replica kinetic energy values
    # energies might be calculated in ||. Close file-handler
    # immediately to avoid conflicts with parallel writing
    fK={i:open("KE_rep%03d.dat"%(i+1),"w+") for i in range(n_reps)}
    for i in range(n_reps): fK[i].close() 
    fT={i:open("Temp_rep%03d.dat"%(i+1),"w+") for i in range(n_reps)}
    for i in range(n_reps): fT[i].close() 

if args.rg:
    # per-replica radius of gyration values
    fR={i:open("Rg_rep%03d.dat"%(i+1),"w+") for i in range(n_reps)}

if args.acmbins:
    # create bins for average contact map population files
    # natQ must be set to 1 or 2 for calculating Q first
    assert args.natQ>0, "Error, Set -natQ 1 or 2 for calculating Q first"
    assert args.acmbins>=1, "Error, -acmbins must be >= 1"
    # create bins for Q values
    Qbins=np.linspace(0,len(cmap_dists)+1,args.acmbins+1)
    # map Q values from 0 to total contacts to corresponding bins
    Qbins=np.clip(np.searchsorted(Qbins,np.arange(1+len(cmap_dists)),
                                  side="right")-1,0,args.acmbins-1)
    # create contact map histogram for each bin and each contact pair
    cmap_hist=np.zeros((args.acmbins,len(cmap_dists)),dtype=int)
    # create histogram for total frames in each bin
    total_frames=np.zeros(args.acmbins,dtype=int)

# precompute replica atom indices
rep_atom_indices=[(n_atoms*i)+np.intp(range(n_atoms)) for i in range(n_reps)]



def Evaluate_edr(XYZ,Vel,index):
    # evaluate potential energy of each frame for a given replica
    # by loading single-copy forcefield in OpenMM/OpenSMOG 
    # and passing the coordinates of the replica

    # XYZ shape = [frames,n_atoms,3] 3:coordinates
    print (XYZ.shape)

    # create SBM object for single copy energy calculations
    sbm_1 = SBM(name="singleCopy", 
                time_step=dt, collision_rate=1.0, 
                r_cutoff=r_cutoff,temperature=T,
                pbc=True, cmm=False)

    # calculation done CPU
    sbm_1.setup_openmm(platform="cpu")

    # load single copy structure and forcefield files 
    sbm_1.loadSystem(Grofile=single_grofile,
                     Topfile=single_topfile,
                     Xmlfile=single_xmlfile)
    # creating the simulation context for energy calculations
    sbm_1.createSimulation()

    # write energy values to file for the given replica
    # loop over all frames for the given replica
    for j in trange(XYZ.shape[0],position=2,
        desc="Calculating energy of rep_%03d"%index):
        #passing co-ordinates to simulation context
        # XYZ[j] shape=[n_atoms,3] 3:coordinates
        sbm_1.simulation.context.setPositions(XYZ[j]*unit.nanometers)
        if Vel is not None:
            #passing velocities to simulation context
            sbm_1.simulation.context.setVelocities(Vel[j]*\
                            (unit.nanometer/unit.picosecond))
        state=sbm_1.simulation.context.getState(getEnergy=True)

        if args.potential:
            with open("PE_rep%03d.dat"%index,"a") as fE:
                #calculating energy for the given coordinates
                PE=state.getPotentialEnergy().value_in_unit\
                            (unit.kilojoules_per_mole)
                #writing PE-file
                fE.write("%.6f\n"%PE)

        if args.kinetic and Vel is not None:
            with open("KE_rep%03d.dat"%index,"a") as fK,\
                 open("Temp_rep%03d.dat"%index,"a") as fT:
                # degrees of freedom
                assert sbm_1.system.getNumParticles()==XYZ.shape[1]
                dof=3*sbm_1.system.getNumParticles()-\
                      sbm_1.system.getNumConstraints()
                KE=state.getKineticEnergy().value_in_unit\
                            (unit.kilojoules_per_mole)
                T_in_RU=2*KE/dof     #Temperature in R.U.
                #writing KE and Temp files
                fK.write("%.6f\n"%KE)
                fT.write("%.6f\n"%T_in_RU)
    return 0


def check_edr(n_reps, check_pe, check_ke, edr_files):
    if not (check_pe or check_ke):
        return

    pe0_list = []
    ke0_list = []
    for ef in edr_files:
        with open(ef) as fin:
            arr = np.float64([
                l.split(",")[1:] for l in fin if l.strip() and not l.startswith("#")
            ])
            if arr.size > 0:
                pe0_list.append(arr[:, 0])
                ke0_list.append(arr[:, 1])

    PE0 = np.concatenate(pe0_list)
    KE0 = np.concatenate(ke0_list)

    print("\n>> Combined vs. Decomposed Replica Energy Checks\n ")
    if check_pe:
        PE = np.float64([np.loadtxt("PE_rep%03d.dat" % (r + 1)) for r in range(n_reps)])
        assert PE.shape[1] == len(PE0)
        pe_diff = np.abs(np.sum(PE, 0) - PE0)
        print("PE total abs error", np.sum(pe_diff))
        print("PE mean abs error", np.mean(pe_diff))

    if check_ke:
        KE = np.float64([np.loadtxt("KE_rep%03d.dat" % (r + 1)) for r in range(n_reps)])
        assert KE.shape[1] == len(KE0)
        ke_diff = np.abs(np.sum(KE, 0) - KE0)
        print("KE total abs error", np.sum(ke_diff))
        print("KE mean abs error", np.mean(ke_diff))


# loop for all input xtc files
for xtcfile in args.xtc:
    assert xtcfile.endswith((".xtc",".h5"))
    frame_start=0
    h5_fin=h5py.File(xtcfile,"r") if (args.kinetic and xtcfile.endswith(".h5")) else None

    # iteratively load trajectory in chunks of frames to avoid memory issues
    for traj in tqdm(md.iterload(xtcfile,top=n_grofile,chunk=args.frames),
              position=0,desc="Loading trajectory %s chunk "%xtcfile): 
        # load coordinates of all replicas in the chunk
        XYZ=traj.xyz  # shape=[frames,n_reps*n_atoms,3] 3:coordinates 
       
        # calculate and write radius of gyration
        if args.rg:   
            # loop over all replicas
            for i in trange(n_reps,position=1,leave=False,
                   desc="Calculating replica Rad.of.Gyr."):
                # load replica i atom indices
                rep_atoms=rep_atom_indices[i]
                # calculate replica i radius of gyration
                Rg=md.compute_rg(traj=traj.atom_slice(rep_atoms))
                # write replica i radius of gyration
                for j in range(len(Rg)):
                    fR[i].write("%.3f\n"%Rg[j])

        # calculate and write Q-values
        if args.natQ>0: 
            # loop over all replicas
            for i in trange(n_reps,position=1,leave=False,
                    desc="Calculating replica Q-values"):
                # load replica i native contact pairs atom indices
                pairs=(n_atoms*i)+cmap_pairs #increment indices 

                # calculate distances for all replica i native contact pairs
                dists=md.compute_distances(traj=traj,
                            periodic=True,atom_pairs=pairs)

                # create an number of frames x number of contacts array
                # of 1s and 0s for native contacts within cutoff distance
                # cutoff distance as q_cutoff * native contact distance
                if args.chi>0:
                    # cutoff distance as fixed value of chi in nm
                    contact_mask=0.1*args.chi>np.abs(dists-cmap_dists)
                else:
                    contact_mask=dists<=q_cutoff*cmap_dists
                Q=np.intp(contact_mask)
              # Q-values as number of native contacts within cutoff distance
                Q=np.sum(Q,1)
              # write contact map and population histograms
                if args.acmbins:
                    # increment total_frames array for each bin 
                    # corresponding to the Q-value of each frame
                    np.add.at(total_frames,(Qbins[Q]),1) 
                    # corresponding frame and contact pair indices
                    frame_idx,pair_idx=np.where(contact_mask)
                    # get bin index for each contact pair in each frame
                    bin_idx=Qbins[Q[frame_idx]]
                    # increment the corresponding contact map histogram
                    np.add.at(cmap_hist,(bin_idx,pair_idx),1)

                if args.natQ==1:
                    #write Q value as number of native contacts
                    for j in range(len(Q)):
                        fQ[i].write("%d\n"%Q[j])
                elif args.natQ==2:
                    #write Q value as fraction of native contacts
                    Q = Q/len(cmap_dists)
                    for j in range(len(Q)):
                        fQ[i].write("%.6f\n"%Q[j])
        
        # calculate and write energy values
        if save_edr:  
            # split the coordinates of all replicas in the chunk 
            # into a list of arrays for parallel processing
            # XYZ shape=[frames,n_reps*n_atoms,3] 3:coordinates
            # split_xyz: list of n_rep arrays of shape=[frames,n_atoms,3]
            split_xyz=[]
            split_vel=[]
            if args.kinetic and h5_fin is not None and "velocities" in h5_fin:
                Vel=h5_fin['velocities'][frame_start: frame_start+XYZ.shape[0]]
                frame_start+=XYZ.shape[0]
            else: Vel=None

            # looping over all replicas
            for i in range(n_reps): 
                # replica i atom indices 
                atoms=rep_atom_indices[i]
                # loading all frames of replica i
                sub_xyz=XYZ[:,atoms,:]
                # adding to list of arrays for parallel processing
                split_xyz.append(sub_xyz)
                # same for velocities
                if Vel is not None: sub_vel=Vel[:,atoms,:]
                else: sub_vel=None
                split_vel.append(sub_vel)

            # delete the large array to free memory
            del(XYZ,Vel) 
            # run Evaluate_edr function in parallel
            Parallel(n_jobs=args.cpu)(
                delayed(Evaluate_edr)(x_data,v_data,f_index) 
                for x_data,v_data,f_index in \
                    zip(split_xyz,split_vel,range(1,n_reps+1)))
            #Evaluate_edr(split_xyz[0],split_vel[0],1)

    if h5_fin is not None:
        h5_fin.close()

# write contact map and population files for each bin
if args.acmbins:
    with open('total_frames.mat',"w+") as fout:
        fout.write(str(total_frames))
    for j in range(args.acmbins):
        # ignore empty bins 
        if total_frames[j]==0: continue 
        # write fraction population of each contact (i,j and j,i) in the bin
        fN=open("Ncmap_%02d.dat"%(j+1),"w+")
        for i in range(len(cmap_pairs)):
            fN.write("%d %d "%tuple(cmap_pairs[i]))
            fN.write("%e\n"%(cmap_hist[j][i]/total_frames[j]))
            fN.write("%d %d "%(cmap_pairs[i][1],cmap_pairs[i][0]))
            fN.write("%e\n"%(cmap_hist[j][i]/total_frames[j]))
        fN.close()

# close all output files
if args.natQ: 
    for i in range(n_reps): fQ[i].close()
if args.rg:
    for i in range(n_reps): fR[i].close() 
if args.potential:
    for i in range(n_reps): fE[i].close() 
if args.kinetic:
    for i in range(n_reps): fK[i].close() 
    for i in range(n_reps): fT[i].close() 

if args.edr:
    assert len(args.edr) == len(args.xtc), "Number of -edr/-e files must match number of -xtc/-f trajectory files"
    check_edr(n_reps, args.potential, args.kinetic, args.edr)
