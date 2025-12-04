#!/bin/bash

cd /home/gourab/matrixFreePR/runN2Complex/

Nodes=1

for TaskperNode in 48                                                     # Tasks per Node
do
sed -i "3s/.*/#SBATCH --ntasks-per-node=$TaskperNode/" slurmMatrix.sh
sed -i "4s/.*/#SBATCH --nodes=$Nodes/" slurmMatrix.sh
# sed -i "8s/.*/#SBATCH --gres=gpu:$TaskperNode/" slurmMatrix.sh

Tasks=$((Nodes*TaskperNode))

for FeOrder in 7 #6 7 8                                # FeOrder
do

for Approach in CM #CM                                    # Approach
do

for Mesh in Hanging #Uniform Hanging                             # Mesh
do

for XC in GGA #LDA GGA
do

for Vec in 256 #8 16 32 64 128 256 512 1024
do

for batchSize in 8 #8 16 32 64 128 256 512 1024
do

mkdir -p benchmarks
/bin/cp -f parameterFile_"$Mesh".prm parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

sed -i "49s/.*/  set POLYNOMIAL ORDER = "$FeOrder"/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
# sed -i "49s/.*/  set POLYNOMIAL ORDER ELECTROSTATICS = "$FeOrder"/" parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$i".prm
sed -i "35s/.*/    set CHEBY WFC BLOCK SIZE                                 = "$Vec"/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "36s/.*/    set WFC BLOCK SIZE                                       = "$Vec"/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "9s/.*/  set DOMAIN VECTORS FILE     = domainVectors_"$Mesh"_"$FeOrder".inp/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "24s/.*/    set TWO BODY CUTOFF               = $batchSize       # batchSize/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

if [ "$Approach" == "MF" ];
then
    sed -i "23s/.*/    set D3 ATM                        = true        # matrixfree/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$Approach" == "CM" ];
then
    sed -i "23s/.*/    set D3 ATM                        = false       # cellmatrix/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

if [ "$XC" == "LDA" ];
then
    sed -i "19s/.*/  set EXCHANGE CORRELATION TYPE       = 2/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
elif [ "$XC" == "GGA" ];
then
    sed -i "19s/.*/  set EXCHANGE CORRELATION TYPE       = 4/" parameterFile_"$Mesh"_"$XC"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
fi

sed -i "34s/.*/FeOrder=$FeOrder/" slurmMatrix.sh
sed -i "36s/.*/Vec=$Vec/" slurmMatrix.sh
sed -i "37s/.*/batchSize=$batchSize/" slurmMatrix.sh
sed -i "38s/.*/Approach=$Approach/" slurmMatrix.sh
sed -i "39s/.*/Mesh=$Mesh/" slurmMatrix.sh
sed -i "40s/.*/XC=$XC/" slurmMatrix.sh
sed -i "41s/.*/Nodes=$Nodes/" slurmMatrix.sh
sed -i "42s/.*/TaskperNode=$TaskperNode/" slurmMatrix.sh

sleep 1

sbatch slurmMatrix.sh

sleep 2

done
done
done
done
done
done
done
