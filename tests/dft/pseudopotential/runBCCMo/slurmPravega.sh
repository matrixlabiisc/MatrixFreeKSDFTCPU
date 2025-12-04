#!/bin/sh
#SBATCH --job-name=CPUMF-DFTFE  # Job name
#SBATCH --ntasks-per-node=48
#SBATCH --nodes=4
#SBATCH --time=00:10:00         # Time limit hrs:min:sec
#SBATCH --partition=small
#SBATCH -A cdsphani_nsm
#SBATCH -o slurm.out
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

FeOrder=7
Quad=$((FeOrder))
Vec=256
batchSize=16
Approach=MF
XC=Stiffness
pseudo=false
Nodes=4
TaskperNode=48
Atoms=431
Tasks=$((Nodes*TaskperNode))

cd /scratch/cdspani/matrixFreeDev/runBCCMo

mpiexec.hydra -n $SLURM_NPROCS /scratch/cdspani/matrixFreeDev/build/release/real/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/HX_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_FP64_real.txt

# mpiexec.hydra -n $SLURM_NTASKS /scratch/cdspani/matrixFreePR/build/release/real/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > HXThreads2_ompProcTrue_real_"$Approach"CPU_v1_b"$batchSize"_Cheb"$Vec"_q"$Quad".txt # benchmarks/HX_BCCMo_v2_Atoms"$Atoms"_"$Approach"_poly"$FeOrder"_q"$Quad"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".txt
