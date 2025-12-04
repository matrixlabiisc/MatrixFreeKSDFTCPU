#!/bin/bash

cd /lustre/orion/nti115/scratch/gourabp/runBenzamide

batchSize=8

for Nodes in 2 #4 8 16 32 64 128
do

for TaskperNode in 56                                                     # Tasks per Node
do
sed -i "6s/.*/#SBATCH -N $Nodes/" slurmFrontier.sh
sed -i "7s/.*/#SBATCH --ntasks-per-node $TaskperNode/" slurmFrontier.sh

Tasks=$((Nodes*TaskperNode))

for Atoms in 16
do

for FeOrder in 7 8 9                                        # FeOrder
do

for Approach in MF CM                                         # Approach
do

for Vec in 64 #8 16 32 64 128 256 512 1024
do

for XC in GGA-PBE #LDA-PZ GGA-PBE Stiffness
do

for pseudo in true # false
do

mkdir -p benchmarks
/bin/cp -f parameters.prm parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm 

sed -i "22s/.*/  set POLYNOMIAL ORDER = "$FeOrder"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "48s/.*/    set CHEBY WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm 
sed -i "49s/.*/    set WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "6s/.*/  set NATOMS                  = "$Atoms"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "8s/.*/  set ATOMIC COORDINATES FILE = coordinates.inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "9s/.*/  set DOMAIN VECTORS FILE     = domainVectors.inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

if [ "$FeOrder" == 7 ];
then
    sed -i "24s/.*/    set MESH SIZE AROUND ATOM               = 0.4/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
    #sed -i "36s/.*/    set BASE MESH SIZE                      = 5.3/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$FeOrder" == 8 ];
then
    sed -i "24s/.*/    set MESH SIZE AROUND ATOM               = 0.4/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
    #sed -i "36s/.*/    set BASE MESH SIZE                      = 6.0/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$FeOrder" == 9 ];
then
    sed -i "24s/.*/    set MESH SIZE AROUND ATOM               = 0.4/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
    #sed -i "36s/.*/    set BASE MESH SIZE                      = 6.2/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

if [ "$Approach" == "MF" ];
then
    sed -i "34s/.*/set D3 ATM = true # matrixFreeFlag/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$Approach" == "CM" ];
then
    sed -i "34s/.*/set D3 ATM = false # cellmatrix/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm 
fi

if [ "$XC" == "LDA-PZ" ];
then
    sed -i "30s/.*/  set EXCHANGE CORRELATION TYPE       = LDA-PZ/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "GGA-PBE" ];
then
    sed -i "30s/.*/  set EXCHANGE CORRELATION TYPE       = GGA-PBE/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "Stiffness" ];
then
    sed -i "35s/.*/    set D4 MBD                        = true/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

sed -i "21s/.*/FeOrder=$FeOrder/" slurmFrontier.sh
sed -i "23s/.*/Vec=$Vec/" slurmFrontier.sh
sed -i "24s/.*/batchSize=$batchSize/" slurmFrontier.sh
sed -i "25s/.*/Approach=$Approach/" slurmFrontier.sh
sed -i "26s/.*/XC=$XC/" slurmFrontier.sh
sed -i "27s/.*/pseudo=$pseudo/" slurmFrontier.sh
sed -i "28s/.*/Nodes=$Nodes/" slurmFrontier.sh
sed -i "29s/.*/TaskperNode=$TaskperNode/" slurmFrontier.sh
sed -i "30s/.*/Atoms=$Atoms/" slurmFrontier.sh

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

