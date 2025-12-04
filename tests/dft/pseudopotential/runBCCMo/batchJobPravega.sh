#!/bin/bash

cd /scratch/cdspani/matrixFreeDev/runBCCMo/

batchSize=16

for Nodes in 4
do

for TaskperNode in 48                                                     # Tasks per Node
do
sed -i "3s/.*/#SBATCH --ntasks-per-node=$TaskperNode/" slurmPravega.sh
sed -i "4s/.*/#SBATCH --nodes=$Nodes/" slurmPravega.sh

Tasks=$((Nodes*TaskperNode))

for Atoms in 127 431 #127 #431
do

for FeOrder in 7 #6 7 8                                        # FeOrder
do

for Approach in MF #CM                                         # Approach
do

for Vec in 256 #8 16 32 64 128 256 512 1024
do

for XC in Stiffness #LDA-PZ GGA-PBE #Stiffness
do

for pseudo in false #true false
do

mkdir -p benchmarks
/bin/cp -f parameterFileCPU.prm parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

sed -i "35s/.*/  set POLYNOMIAL ORDER = "$FeOrder"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "49s/.*/    set CHEBY WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "50s/.*/    set WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "6s/.*/  set NATOMS                  = "$Atoms"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "8s/.*/  set ATOMIC COORDINATES FILE = coordinates_"$Atoms".inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "9s/.*/  set DOMAIN VECTORS FILE     = domainVectors_"$Atoms".inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

if [ "$Atoms" == 127 ];
then
    sed -i "48s/.*/    set NUMBER OF KOHN-SHAM WAVEFUNCTIONS                    = 1024/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$Atoms" == 431 ];
then
    sed -i "48s/.*/    set NUMBER OF KOHN-SHAM WAVEFUNCTIONS                    = 3840/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

if [ "$Approach" == "MF" ];
then
    sed -i "28s/.*/set D3 ATM = true # matrixFreeFlag/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$Approach" == "CM" ];
then
    sed -i "28s/.*/set D3 ATM = false # cellmatrix/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

if [ "$XC" == "LDA-PZ" ];
then
    sed -i "24s/.*/  set EXCHANGE CORRELATION TYPE       = LDA-PZ/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "GGA-PBE" ];
then
    sed -i "24s/.*/  set EXCHANGE CORRELATION TYPE       = GGA-PBE/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "Stiffness" ];
then
    sed -i "29s/.*/    set D4 MBD                        = true/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

sed -i "39s/.*/FeOrder=$FeOrder/" slurmPravega.sh
sed -i "41s/.*/Vec=$Vec/" slurmPravega.sh
sed -i "42s/.*/batchSize=$batchSize/" slurmPravega.sh
sed -i "43s/.*/Approach=$Approach/" slurmPravega.sh
sed -i "44s/.*/XC=$XC/" slurmPravega.sh
sed -i "45s/.*/pseudo=$pseudo/" slurmPravega.sh
sed -i "46s/.*/Nodes=$Nodes/" slurmPravega.sh
sed -i "47s/.*/TaskperNode=$TaskperNode/" slurmPravega.sh
sed -i "48s/.*/Atoms=$Atoms/" slurmPravega.sh

sleep 1

sbatch slurmPravega.sh

sleep 2

done
done
done
done
done
done
done
done
