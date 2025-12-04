#!/bin/sh
#SBATCH -A nti115
#SBATCH -J MFBCCMo
#SBATCH -t 00:15:00
#SBATCH -p batch
#SBATCH -N 10
#SBATCH --ntasks-per-node 56
#SBATCH -o job.out

export OMP_NUM_THREADS=1
export MPICH_VERSION_DISPLAY=1
export MPICH_ENV_DISPLAY=1
export MPICH_OFI_NIC_POLICY=NUMA
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_SMP_SINGLE_COPY_MODE=NONE

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST/lib
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$INST/lib/lib64
export LD_LIBRARY_PATH=$CRAY_LD_LIBRARY_PATH:$LD_LIBRARY_PATH

FeOrder=9
Quad=$((FeOrder))
Vec=256
batchSize=4
Approach=CM
XC=Stiffness
pseudo=true
Nodes=10
TaskperNode=56
Atoms=1023
Tasks=$((Nodes*TaskperNode))

echo "SLURM_NTASKS $SLURM_NTASKS"

export BASE=/lustre/orion/nti115/scratch/gourabp/dftfe_matrixFreeDev/build/release/complex

srun -n $SLURM_NTASKS -c 1 $BASE/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/chebyBCCMo_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_RCHFSI_chebFilFP32_rrFP32_complex_n"$Tasks".txt

#srun -n $SLURM_NTASKS -c 1 $BASE/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/HXBCCMo_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_FP64_complex_n"$Tasks".txt

#/sw/frontier/forge/23.1/bin/ddt --offline --output=ddtOut"$Approach".html srun -n $SLURM_NTASKS -c 1 $BASE/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > testReal"$Approach".txt

