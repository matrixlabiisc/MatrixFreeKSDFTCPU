#!/bin/bash

cd /vol0006/mdt1/data/hp240360/gourab/runBenzamide

batchSize=16

for Nodes in 20
do

for TaskperNode in 4                                                     # Tasks per Node
do
sed -i "2s/.*/#PJM -L "node=$Nodes"/" jobFugaku.sh
sed -i "5s/.*/#PJM --mpi "max-proc-per-node=$TaskperNode"/" jobFugaku.sh

Tasks=$((Nodes*TaskperNode))

for Atoms in 16
do

for FeOrder in 7 9 #7 8 9                                        # FeOrder
do

for Approach in MF CM                                         # Approach
do

for Vec in 64
do

for XC in GGA-PBE #LDA-PZ GGA-PBE Stiffness
do

for pseudo in true #true false
do

mkdir -p benchmarks
/bin/cp -f parameters.prm parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

sed -i "22s/.*/  set POLYNOMIAL ORDER = "$FeOrder"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "48s/.*/    set CHEBY WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "49s/.*/    set WFC BLOCK SIZE = "$Vec"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "6s/.*/  set NATOMS                  = "$Atoms"/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "8s/.*/  set ATOMIC COORDINATES FILE = coordinates.inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm
sed -i "9s/.*/  set DOMAIN VECTORS FILE     = domainVectors.inp/" parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm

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

sed -i "20s/.*/FeOrder=$FeOrder/" jobFugaku.sh
sed -i "22s/.*/Vec=$Vec/" jobFugaku.sh
sed -i "23s/.*/batchSize=$batchSize/" jobFugaku.sh
sed -i "24s/.*/Approach=$Approach/" jobFugaku.sh
sed -i "25s/.*/XC=$XC/" jobFugaku.sh
sed -i "26s/.*/pseudo=$pseudo/" jobFugaku.sh
sed -i "27s/.*/Nodes=$Nodes/" jobFugaku.sh
sed -i "28s/.*/TaskperNode=$TaskperNode/" jobFugaku.sh
sed -i "29s/.*/Atoms=$Atoms/" jobFugaku.sh

sleep 1

pjsub jobFugaku.sh

sleep 2

done
done
done
done
done
done
done
done
