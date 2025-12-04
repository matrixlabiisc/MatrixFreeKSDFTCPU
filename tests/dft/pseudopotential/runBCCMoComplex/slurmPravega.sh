#!/bin/sh
#SBATCH --job-name=BCCMoMF  # Job name
#SBATCH --ntasks-per-node=48
#SBATCH --nodes=16
#SBATCH --time=00:15:00         # Time limit hrs:min:sec
#SBATCH --partition=debug
#SBATCH -A cdsphani_nsm
#SBATCH -o job.out
#SBATCH --exclusive
#SBATCH --exclude=hm[138],cn[001-434]

echo "Number of Nodes Allocated     = $SLURM_JOB_NUM_NODES"
echo "Number of Tasks Allocated     = $SLURM_NTASKS"
echo "Number of Cores/Task Allocated = $SLURM_CPUS_PER_TASK"

. /opt/ohpc/admin/lmod/8.1.18/init/bash
spack unload -a
module purge
. /scratch/cdskod/spack/spack/share/spack/setup-env.sh
spack load gcc intel-oneapi-mpi intel-oneapi-mkl%gcc@12.2.0 cmake%gcc@12.2.0 hwloc%gcc@12.2.0 ucx ninja pkgconf /hgcgsnw
OMP_PROC_BIND=TRUE
ulimit -c 0
ulimit -s unlimited
ulimit -d unlimited
ulimit -Sc unlimited
ulimit -n
ulimit -aH

export LIBRARY_PATH="/home-ext/apps/spack/opt/spack/linux-centos7-cascadelake/gcc-11.2.0/zlib-1.2.11-2r3jtjxvltasn7jh64vhgfg6ikrckiy7/lib:$LIBRARY_PATH"
export CPATH="/home-ext/apps/spack/opt/spack/linux-centos7-cascadelake/gcc-11.2.0/zlib-1.2.11-2r3jtjxvltasn7jh64vhgfg6ikrckiy7/include:$CPATH"
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:/scratch/cdspani/libxsmm/lib"

export I_MPI_HYDRA_BOOTSTRAP=slurm
export ELPA_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1

FeOrder=9
Quad=$((FeOrder))
Vec=256
batchSize=8
Approach=CM
XC=GGA-PBE
pseudo=true
Nodes=16
TaskperNode=48
Atoms=431
Tasks=$((Nodes*TaskperNode))

cd /scratch/cdspani/matrixFreeDev/runBCCMoComplex

mpiexec.hydra -n $SLURM_NPROCS /scratch/cdspani/matrixFreeDev/build/release/complex/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/chebyBCCMo_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_RCHFSI_chebFilFP32_rrFP32_complex_n"$Tasks".txt

#mpiexec.hydra -n $SLURM_NPROCS /scratch/cdspani/matrixFreeDev/build/release/complex/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/HXBCCMo_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_FP64_complex_n"$Tasks".txt

