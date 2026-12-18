box_x=0.000
box_y=0.000
box_z=0.000
seed=1997 #default for gromacs 4.5.4
echo -e "EMPTY GROFILE\n0\n$box_x $box_y $box_z" > _temp_0.gro
echo -e "pbc = xyz" > pbcBox.mdp
#for GROMACS v4 (<v5)
genbox -seed ${seed} -cp _temp_0.gro -ci GRO_TOP_XML/prot_opensmog.gro -nmol 16 -try 100 -o _temp_1.gro
#for GROMACS v5 (>=v5)
#gmx insert-molecules -cp _temp_1.gro -ci GRO_TOP_XML/prot_opensmog.gro -nmol 16 -try 100 -o _temp_1.gro
grompp -f pbcBox.mdp -c _temp_1.gro -p opensmog.top -o _temp_.tpr  -po _temp_.mdp
echo 0 | trjconv -f _temp_1.gro -s _temp_.tpr -o opensmog.gro -pbc mol -ur rect
rm pbcBox.mdp _temp_*
echo "NOTE: at higher nmol values in smaller box (high number density), beyond a certain nmol value, genbox outputs will be Identical. To avoid this, the order of molecules in genbox commands can be shuffled."