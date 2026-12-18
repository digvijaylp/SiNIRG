import numpy as np
import sys
assert len(sys.argv)==3 # script-name, gro-file, n_reps

"""
Script for generating multiple-replica file for
SARS-CoV spike-proteins, anchored to an XY-plane.
"""

del (sys.argv[0]) # delete script name
# single-replica grofile name
gro_args=[x for x in sys.argv if x.endswith(".gro")]
num_args=[x for x in sys.argv if not x.endswith(".gro")]
assert len(gro_args)==1 and len(num_args)==1, "Usage: python combine_in_XY.py <file.gro> <n_reps>"
grofile=gro_args[0]
# number of replicas to add
nreps=int(num_args[0])
assert nreps >= 1, "n_reps must be >= 1"


def parseGRO(infile):
    # load gro file data
    with open(infile) as fin:
        # loading number of atoms from line 2
        natoms=int([fin.readline() for x in range(2)][1])
        # loading grofile lines
        data=[fin.readline() for x in range(natoms)]
        assert len(data)==natoms, f"Expected {natoms} atom lines in {infile}, got {len(data)}"
        # loading coordinates from lines
        XYZ=np.float64([[l[20:28],l[28:36],l[36:44]] for l in data])
        # removing coordinate and atom number data from lines
        data=[l[:15] for l in data]
    return data,XYZ


def align2Z(XYZ):
    # function to reorient the protein II to Z-axis
    # upper target CAs 293 from each chain of the trimer
    # above the membrane
    u_set=[293,709,1125]
    # lower target CAs 414 from each chain of the trimer
    # below the membrane
    l_set=[414,830,1246]

    # convert to XYZ indices (starting from 0)
    u_set=np.intp(u_set)-1
    l_set=np.intp(l_set)-1
    max_idx=max(np.max(u_set), np.max(l_set))
    assert len(XYZ) > max_idx, f"System has {len(XYZ)} atoms, needs at least {max_idx + 1} for alignment indices"

    # centroids of the upper and lower triplets
    u_xyz=np.mean(XYZ[u_set],0)
    l_xyz=np.mean(XYZ[l_set],0)

    # vector along the two centroids
    spike_vec=u_xyz-l_xyz
    norm=np.linalg.norm(spike_vec)
    assert norm > 1e-12, "Degenerate vector between upper and lower centroids"
    # unit vector along the two centroids
    u=spike_vec/norm

    # cos and sin theta (theta with Z-axis)
    # u.[0,0,1]=u[2]
    cos_theta=np.clip(u[2], -1.0, 1.0)
    sin_theta=np.sqrt(max(0.0, 1.0 - cos_theta**2))

    # normal to u and z-axis: rotation axis
    n=np.cross(u,[0,0,1])
    n_norm=np.linalg.norm(n)
    if n_norm > 1e-12:
        n=n/n_norm
        # rotation matrix
        K=np.float64([[    0, -n[2],  n[1]],
                      [ n[2],     0, -n[0]],
                      [-n[1],  n[0],     0]])
        R=np.eye(3)+(sin_theta*K)+((1.0-cos_theta)*np.dot(K,K))
        reoriented_XYZ=np.dot(XYZ,R.T)
    else:
        # Already parallel (+Z) or anti-parallel (-Z) to Z-axis
        reoriented_XYZ=XYZ if cos_theta >= 0.0 else np.dot(XYZ, np.diag([1.0, -1.0, -1.0]))

    # new centroids of the upper and lower triplets
    u_xyz=np.mean(reoriented_XYZ[u_set],0)
    l_xyz=np.mean(reoriented_XYZ[l_set],0)

    # Z_ref 10.106 for the membrane, used in OpenSMOG script
    # point for the 293 and 414 centroid 25.022,6.721 
    z_offset=np.float64([0,0,6.721])
    # re-center the trimer
    reoriented_XYZ=reoriented_XYZ-l_xyz+z_offset
    return reoriented_XYZ


def writeNRepGRO(outfile,lines,XYZ,N):
    # write N-rep gro file 

    str_gap= 20.0        # in nm, space b/w structures 
    natoms=N*len(XYZ)    # total number of atoms for all replicas
    grid_dim=int(np.ceil(N**0.5)) # 2D grid dimensions as no. of cells

    # transform vector at the center of 2D cell, leaving buffer zones
    transvec=str_gap*np.float64([(x+2.5,y+2.5,0)
                     for y in range(grid_dim) for x in range(grid_dim)])

    # write multiple replica file
    with open(outfile,"w+") as fout:
        # grofile first line
        fout.write("GRO with %d replicas.\n"%N)
        fout.write("%d\n"%natoms)
        atcount=0
        for n in range(N):
            # transforming coordinates for nth replica
            coords=XYZ+transvec[n]
            print ("Rep",n,transvec[n])
            for x in range(len(lines)):
                atcount+=1
                fout.write("%s%5d"%(lines[x],atcount%100000))
                fout.write("%8.3f%8.3f%8.3f\n"%tuple(coords[x]))
        # write GRO file Box line
        box_dim=(grid_dim+4)*str_gap
        # X and Y dimensions depend on number of replicas, 
        # Z dimension is fixed at 100.0 nm
        fout.write("%8.3f%8.3f%8.3f\n"%(box_dim,box_dim,5*str_gap))
    return 1

# extracting data from gro file
data,XYZ=parseGRO(grofile)
# aligning transmembrane region to Z-axis
XYZ=align2Z(XYZ)
# write GRO file for N-replicas
outgro=grofile.replace(".gro",".%dnir.gro"%nreps)
writeNRepGRO(lines=data,XYZ=XYZ,N=nreps,outfile=outgro)
