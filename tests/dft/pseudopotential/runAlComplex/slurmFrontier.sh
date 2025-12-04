#!/bin/sh
#SBATCH -A nti115
#SBATCH -J MFAl
#SBATCH -t 00:05:00
#SBATCH -p batch
#SBATCH -N 4
#SBATCH --ntasks-per-node 56

export OMP_NUM_THREADS=1
export MPICH_VERSION_DISPLAY=1
export MPICH_ENV_DISPLAY=1
export MPICH_OFI_NIC_POLICY=NUMA
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST/lib
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST/lib/lib64
export LD_LIBRARY_PATH=$CRAY_LD_LIBRARY_PATH:$LD_LIBRARY_PATH

FeOrder=7
Quad=$((FeOrder))
Vec=256
batchSize=
Approach=MF
XC=Stiffness
pseudo=true
Nodes=4
TaskperNode=56
Atoms=147
Tasks=$((Nodes*TaskperNode))

echo "SLURM_NTASKS $SLURM_NTASKS"

export BASE=/lustre/orion/nti115/scratch/gourabp/dftfe_matrixFreeDev/build/release/complex
srun -n $SLURM_NTASKS -c 1 $BASE/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/HXAl_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_FP64_complex_n"$Tasks".txt
#/sw/frontier/forge/23.1/bin/ddt --offline --output=ddtOut"$Approach".html srun -n $SLURM_NTASKS -c 1 $BASE/dftfe parameterFile_"$XC"_Atoms"$Atoms"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > testRealMF.txt # benchmarks/chebyHXAl_"$XC"_Atoms"$Atoms"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks"

