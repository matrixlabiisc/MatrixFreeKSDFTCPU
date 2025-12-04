#!/bin/bash

cd /lustre/orion/nti115/scratch/gourabp/runAlComplex

batchSize=4

for Nodes in 4
do

for TaskperNode in 56                                                     # Tasks per Node
do
sed -i "6s/.*/#SBATCH -N $Nodes/" slurmFrontier.sh
sed -i "7s/.*/#SBATCH --ntasks-per-node $TaskperNode/" slurmFrontier.sh

Tasks=$((Nodes*TaskperNode))

for Atoms in 147 #561
do

for FeOrder in 7 #6 7 8                                        # FeOrder
do

for Approach in MF #CM                                         # Approach
do

for Vec in 256 #8 16 32 64 128 256 512 1024
do

for XC in LDA-PZ GGA-PBE Stiffness
do

for pseudo in true #true false
do

mkdir -p benchmarks
/bin/cp -f parameterFileCPU.prm parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm 

sed -i "32s/.*/  set POLYNOMIAL ORDER = "$FeOrder"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "47s/.*/    set CHEBY WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm 
sed -i "48s/.*/    set WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "6s/.*/  set NATOMS                  = "$Atoms"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "8s/.*/  set ATOMIC COORDINATES FILE = coordinates_"$Atoms".inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "9s/.*/  set DOMAIN VECTORS FILE     = domainVectors_"$Atoms".inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

if [ "$Atoms" == 147 ];
then
    sed -i "46s/.*/    set NUMBER OF KOHN-SHAM WAVEFUNCTIONS                    = 256/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$Atoms" == 561 ];
then
    sed -i "46s/.*/    set NUMBER OF KOHN-SHAM WAVEFUNCTIONS                    = 1024/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

if [ "$Approach" == "MF" ];
then
    sed -i "26s/.*/set D3 ATM = true # matrixFreeFlag/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$Approach" == "CM" ];
then
    sed -i "26s/.*/set D3 ATM = false # cellmatrix/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm 
fi

if [ "$XC" == "LDA-PZ" ];
then
    sed -i "22s/.*/  set EXCHANGE CORRELATION TYPE       = LDA-PZ/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "GGA-PBE" ];
then
    sed -i "22s/.*/  set EXCHANGE CORRELATION TYPE       = GGA-PBE/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "Stiffness" ];
then
    sed -i "27s/.*/    set D4 MBD                        = true/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

sed -i "20s/.*/FeOrder=$FeOrder/" slurmFrontier.sh
sed -i "22s/.*/Vec=$Vec/" slurmFrontier.sh
sed -i "23s/.*/batchSize=$batchSize/" slurmFrontier.sh
sed -i "24s/.*/Approach=$Approach/" slurmFrontier.sh
sed -i "25s/.*/XC=$XC/" slurmFrontier.sh
sed -i "26s/.*/pseudo=$pseudo/" slurmFrontier.sh
sed -i "27s/.*/Nodes=$Nodes/" slurmFrontier.sh
sed -i "28s/.*/TaskperNode=$TaskperNode/" slurmFrontier.sh
sed -i "29s/.*/Atoms=$Atoms/" slurmFrontier.sh

sleep 1

sbatch slurmFrontier.sh

sleep 2

done
done
done
done
done
done
done
done

