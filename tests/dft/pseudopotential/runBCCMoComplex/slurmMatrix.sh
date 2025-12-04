#!/bin/bash
#SBATCH --job-name=CPUMF               # Job name
#SBATCH --ntasks-per-node=48
#SBATCH --nodes=2
##SBATCH --nodelist=node2
#SBATCH --time=06:00:00                # Time limit hrs:min:sec
##SBATCH -o slurm.out
##SBATCH --gres=gpu:1
##SBATCH --exclusive
##SBATCH --dependency=singleton

echo "Number of Nodes Allocated      = $SLURM_JOB_NUM_NODES"
echo "Number of Tasks Allocated      = $SLURM_NPROCS"
echo "Number of Cores/Task Allocated = $SLURM_CPUS_PER_TASK"

module load cuda/12.6 openmpi/gcc13cuda126 modulefiles/compiler-rt/2025.0.4 modulefiles/tbb/2022.0 modulefiles/mkl/2025.0

export OMP_NUM_THREADS=1
export DFTFE_NUM_THREADS=1
export DEAL_II_NUM_THREADS=1
# export OMPI_MCA_btl=^openib
# export OMPI_MCA_pml=ucx
export OMPI_MCA_coll_hcoll_enable=0
# export UCX_NET_DEVICES=mlx5_0:1
# export UCX_LOG_LEVEL=error

cd /home/gourabp/matrixFreeDev/runBCCMoComplex

FeOrder=8
Quad=$((FeOrder))
Vec=256
batchSize=8
Approach=CM
XC=GGA-PBE
pseudo=true
Nodes=2
TaskperNode=48
Atoms=127
Tasks=$((Nodes*TaskperNode))

# mpirun -n $SLURM_NPROCS --mca btl ^openib /home/gourabp/matrixFreeDev/build/release/complex/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/HX_BCCMo_complex_N"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".txt

/storage/dftfeDependencies/likwid/install/bin/likwid-mpirun --mpi openmpi -n $SLURM_NPROCS -g MEM_DP -m /home/gourabp/matrixFreeDev/build/release/complex/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > benchmarks/roofline_HX_BCCMo_complex_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".txt

# /apps/arm/bin/ddt --offline --output=test"$Approach".html --debug mpirun -n $SLURM_NPROCS --mca btl ^openib /home/gourabp/matrixFreeDev/build/release/complex/dftfe parameterFile_Atoms"$Atoms"_"$Approach"_"$XC"_pseudo"$pseudo"_poly"$FeOrder"_vec"$Vec"_batchSize"$batchSize"_n"$Tasks".prm > test_HX_"$XC"_"$Approach"_"$Mesh"_vec"$Vec"_n"$Tasks".txt

# ncu -f -o profile_Fe"$FeOrder" --profile-from-start off --target-processes all --set full mpirun -n "$SLURM_NPROCS" --mca btl ^openib /home/gourab/matrixFree/build/release/complex/dftfe parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$TaskperNode".prm > test_"$Approach".txt

# mpirun -n "$SLURM_NPROCS" --mca btl ^openib /home/gourab/matrixFree/build/release/complex/dftfe parameterFile_"$Mesh"_"$Approach"_poly"$FeOrder"_vec"$Vec"_n"$TaskperNode".prm > HX_q"$Quad"_"$Mesh"_FP64Comm_"$Approach"_poly"$FeOrder"_vec"$Vec"_gpu"$Tasks"_noOverlap.txt

# mpirun -n "$SLURM_NPROCS" --mca btl ^openib "./wrapMatrix.sh" "$FeOrder" "$Vec" "$Approach" "$Nodes" "$Mesh" "$TaskperNode"
