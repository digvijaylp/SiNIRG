import sys
import numpy as np
import mdtraj as md
import random as rnd
from OpenSMOGmod import SBM
from openmm import unit
from openmmplumed import PlumedForce
from tqdm import trange,tqdm


# step 1. Replica Exchange 
n_reps=64
outinterval=2000
n_steps_per_exchange=10000
n_exchanges=40000
T=1.2056 #Simulation temperature 
T_in_K=T/0.008314 #KJ/mol

class ReplicaExchange():

    def __init__(self,n_reps,n_frames,temperature,grofile,plumedfile,extend):
        self.n_reps=n_reps
        self.n_frames=int(n_frames)-1
        with open(grofile) as fin:
            total_n_atoms=int([fin.readline() for i in range(2)][-1])
        self.n_atoms=int(total_n_atoms/self.n_reps)
        self.exch_index=0
        self.rep_indices=np.intp(list(range(0,n_reps)))
        self.beta=1.0/temperature

        with open(plumedfile) as fin:
            temp=list()
            for line in fin:
                temp.append([x.split("=")[1] for x in line.split() if "KAPPA=" in x or "AT=" in x])
            self.Kq,self.Q0=(np.float64(temp).T)
            del(temp)

        if not extend:
            with open("exchange_probab.xvg","w+") as fout:
                fout.write("%05d %5.3f "%(self.exch_index,0.0))
                for i in range(self.n_reps-1): fout.write("%5.3f "%0.0)
            with open("replica_index.xvg","w+") as fout:
                fout.write("%05d %5d "%(self.exch_index,0))
                for x in self.rep_indices: fout.write("%5d "%x)
        else: 
            print (len(self.rep_indices))
            with open("replica_index.xvg","rb") as fin: #binary mode
                fin.seek(-2, 2) #second last byte
                while fin.read(1) != b"\n": # move backwards until newline
                    fin.seek(-2, 1) 
                lastline=fin.readline().decode() 
                self.exch_index=int(lastline.split()[0])
                self.rep_indices=np.intp(lastline.split()[2:2+self.n_reps])
                print (self.exch_index,self.rep_indices)
        return 

    def readLastCV(self,cvfile):
        with open(cvfile,"rb") as fin: #binary mode
            fin.seek(-2, 2) #second last byte
            while fin.read(1) != b"\n": # move backwards until newline
                fin.seek(-2, 1) 
            lastline=fin.readline().decode() 
        self.Q1=np.float64(lastline.split()[1:self.n_reps+1])
        #self.R1=np.float64(lastline.split()[self.n_reps+1:])
        return float(lastline.split()[0])

    def metropolisCrit(self):
        self.exch_index+=1 #increment exchange step
        swap_Q=self.Q1.copy()
        for i in range(self.exch_index%2,self.n_reps-1,2):
            swap_Q[i],swap_Q[i+1]=self.Q1[i+1],self.Q1[i]
        U_curr=0.5*self.Kq*(self.Q1-self.Q0)**2 #U1 current energy 
        U_swap=0.5*self.Kq*(swap_Q-self.Q0)**2 #U2 swapped energy

        pcheck=np.round(rnd.uniform(0,1),3) #random event b/w 0-1
        fout=open("exchange_probab.xvg","a") 
        fout.write("\n%05d %5.3f "%(self.exch_index,pcheck))
        exch_prob=np.zeros(self.n_reps-1)
        for i in range(self.exch_index%2,self.n_reps-1,2):
            #delta=(U1[i+1]-U1[i]-U2[i+1]+U2[i])
            delta = (U_swap[i]+U_swap[i+1])-(U_curr[i]+U_curr[i+1])
            exch_prob[i]=np.min([1.0,np.exp(-1*self.beta*delta)])
            #print (delta<0,"%f"%exch_prob[i])
        for p in exch_prob:
            fout.write("%5.3f "%p)
        exch_prob=np.round(exch_prob,3)
        self.swap=np.intp(exch_prob>pcheck)
        #for i in range(len(exch_prob)):
        #    print (exch_prob[i],pcheck,self.swap[i])
        fout.close()
        return exch_prob

    def exchangeXYZ(self,XYZ):
        #divide co-ordinates replicate wise
        XYZ=[XYZ[(self.n_atoms*i)+np.intp(range(self.n_atoms))] \
                                    for i in range(self.n_reps)]
        
        fout=open("replica_index.xvg","a")
        fout.write("\n%05d %5d "%(self.exch_index,np.sum(self.swap)))
        assert len(self.swap)==len(self.rep_indices)-1
        for i in range(len(self.swap)):
            if self.swap[i]==1:
                a,b=self.rep_indices[i:i+2]
                self.rep_indices[i:i+2]=b,a
                #print (XYZ[i][0],XYZ[i][-1])
                #print (XYZ[i+1][0],XYZ[i+1][-1])
                a,b=XYZ[i].copy(),XYZ[i+1].copy()
                XYZ[i],XYZ[i+1]=b.copy(),a.copy()
                #print (XYZ[i][0],XYZ[i][-1])
                #print (XYZ[i+1][0],XYZ[i+1][-1])
        for x in self.rep_indices: fout.write("%5d "%x)
        fout.close()
        swapped_XYZ=np.concatenate(XYZ)*unit.nanometers
        return swapped_XYZ

# 2. Create SBM object 
sbm_n = SBM(name="Output", time_step=0.0005, collision_rate=1.0, r_cutoff=3.0, temperature=T, pbc=True, cmm=True)

# 3. Load system 
savefolder="Output_00"
extend_simulations=False
n_grofile = "./combined_files/opensmog.64nir_0.gro"
n_topfile = "./combined_files/opensmog.top"
n_xmlfile = "./combined_files/opensmog.xml"
n_modfile = "./combined_files/opensmog.64nir.mod.xml"

n_chkfile = [x for x in sys.argv if x.endswith(".chk")]
if len(n_chkfile)>0:
    extend_simulations=True
    savefolder="Output_01"


sbm_n.setup_openmm(platform="cuda", GPUindex="default")
sbm_n.loadSystemFiles(Grofile=n_grofile, Topfile=n_topfile, Xmlfile=n_xmlfile,Modfile=n_modfile)

# 4 Initiate ReplicaExchange object 
repex=ReplicaExchange(n_frames=n_steps_per_exchange/outinterval,n_reps=n_reps,temperature=T,grofile=n_grofile,plumedfile="plumed_files/restraints.dat",extend=extend_simulations)

# 5. ADD PLUMED FORCE BEFORE CREATING SIMULATION -- the weights should be 0.5*number of contacts? or just number of contacts
plumed_script = """
INCLUDE FILE=./plumed_files/contactmaps.dat
INCLUDE FILE=./plumed_files/restraints.dat
INCLUDE FILE=./plumed_files/print.dat
"""
plumed=PlumedForce(plumed_script)
sbm_n.system.addForce(plumed)

# 6. Build and Minimize 
sbm_n.createSimulation()
sbm_n.saveFolder(savefolder)
sbm_n.createReporters(trajectory=True, trajectoryFormat="xtc",
                    energies=True, energy_components=True,
                    interval=outinterval, checkpoint=True, checkpointInterval=5*outinterval)
#sbm_n.minimize(tolerance=1.0, maxIterations=0)

# 7. Run Simulation 
time=0.0
start_from=repex.exch_index
exchange_progres=trange(start_from,n_exchanges,position=0,desc="t=%.3f"%time)
if extend_simulations:
    sbm_n.simulation.loadCheckpoint(n_chkfile[0])
    state=sbm_n.simulation.context.getState(getPositions=True)
    XYZ=state.getPositions(asNumpy=True)
    time=repex.readLastCV(cvfile="COLVAR")
    exchange_progres.set_description("t=%.3f"%time)
    repex.metropolisCrit()

for i in exchange_progres:
    #sbm_n.logFileName="OS_exch_%i.log"%i
    if i>0:
        swapped_XYZ=repex.exchangeXYZ(XYZ=XYZ)
        sbm_n.simulation.context.setPositions(swapped_XYZ)
        #sbm_n.started=0 not required above v1.2
    sbm_n.run(nsteps=n_steps_per_exchange, report=False) #True , interval=outinterval)
    state=sbm_n.simulation.context.getState(getPositions=True)
    XYZ=state.getPositions(asNumpy=True)
    time=repex.readLastCV(cvfile="COLVAR")
    exchange_progres.set_description("t=%.3f"%time)
    repex.metropolisCrit()
exchange_progres.close()
print (">> edned")    


