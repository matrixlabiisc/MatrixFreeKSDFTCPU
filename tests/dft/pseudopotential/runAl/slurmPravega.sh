#!/bin/sh
#SBATCH --job-name=AlMF  # Job name
#SBATCH --ntasks-per-node=48
#SBATCH --nodes=4
#SBATCH --time=00:15:00         # Time limit hrs:min:sec
#SBATCH --partition=small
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

ulimit -c 0
ulimit -s unlimited
ulimit -d unlimited
ulimit -Sc unlimited
ulimit -n
ulimit -aH

export LIBRARY_PATH="/home-ext/apps/spack/opt/spack/linux-centos7-cascadelake/gcc-11.2.0/zlib-1.2.11-2r3jtjxvltasn7jh64vhgfg6ikrckiy7/lib:$LIBRARY_PATH"
export CPATH="/home-ext/apps/spack/opt/spack/linux-centos7-cascadelake/gcc-11.2.0/zlib-1.2.11-2r3jtjxvltasn7jh64vhgfg6ikrckiy7/include:$CPATH"
export I_MPI_HYDRA_BOOTSTRAP=slurm
export ELPA_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1

cd /scratch/cdspani/matrixFreeDev/runAl/

FeOrder=7
Quad=$((FeOrder))
Vec=256
batchSize=16
Approach=MF
XC=Stiffness
pseudo=true
Nodes=4
TaskperNode=48
Atoms=147
Tasks=$((Nodes*TaskperNode))

mpiexec.hydra -n $SLURM_NTASKS /scratch/cdspani/matrixFreeDev/build/release/real/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/chebyAl_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_RCHFSI_chebFilFP32_rrFP32_real_n"$Tasks".txt

#mpiexec.hydra -n $SLURM_NTASKS /scratch/cdspani/matrixFreeDev/build/release/real/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/HX_AlNP_"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_FP64_real_n"$Tasks".txt

