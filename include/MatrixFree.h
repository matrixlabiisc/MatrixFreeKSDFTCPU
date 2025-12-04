// ---------------------------------------------------------------------
//
// Copyright (c) 2017-2022  The Regents of the University of Michigan and DFT-FE
// authors.
//
// This file is part of the DFT-FE code.
//
// The DFT-FE code is free software; you can use it, redistribute
// it, and/or modify it under the terms of the GNU Lesser General
// Public License as published by the Free Software Foundation; either
// version 2.1 of the License, or (at your option) any later version.
// The full text of the license can be found in the file LICENSE at
// the top level of the DFT-FE distribution.
//
// ---------------------------------------------------------------------
//


#ifndef matrixFree_H_
#define matrixFree_H_
#include <MatrixFreeBase.h>
#include <MatrixFreeDevice.h>

#include <vectorization.h>
#include <linearAlgebraOperations.h>
#include <vectorUtilities.h>
#include <oncvClass.h>
// #include <mkl.h>

#ifdef _OPENMP
#  include <omp.h>
#else
#  define omp_get_thread_num() 0
#endif

namespace dftfe
{
  /**
   * @brief MatrixFree class template. template parameter nDofsPerDim
   * is the finite element polynomial order. nQuadPointsPerDim is the order of
   * the Gauss quadrature rule. batchSize is the size of batch tuned to hardware
   *
   * @author Gourab Panigrahi
   */
  template <typename T,
            dftfe::utils::MemorySpace memorySpace,
            unsigned int              nDofsPerDim,
            unsigned int              nQuadPointsPerDim,
            unsigned int              batchSize,
            unsigned int              subBatchSize>
  class MatrixFree : public MatrixFreeBase<T, memorySpace>
  {
  public:
    static constexpr bool d_isComplex =
      std::is_same_v<dataTypes::number, std::complex<double>>;

    typedef std::conditional_t<d_isComplex, std::complex<T>, T> DataType;

    /// Constructor
    MatrixFree(
      const MPI_Comm &mpi_comm,
      const bool      useDevice,
      std::shared_ptr<
        dftfe::basis::FEBasisOperations<dataTypes::number,
                                        double,
                                        dftfe::utils::MemorySpace::HOST>>
        basisOperationsPtrHost,
      std::shared_ptr<dftfe::linearAlgebra::BLASWrapper<memorySpace>>
        BLASWrapperPtr,
      std::shared_ptr<AtomicCenteredNonLocalOperator<DataType, memorySpace>>
        ONCVnonLocalOperator,
      std::shared_ptr<dftfe::oncvClass<dataTypes::number, memorySpace>>
                         oncvClassPtr,
      const bool         isLDA,
      const bool         isStiffness,
      const bool         isPseudopotential,
      const unsigned int nVectors);


    /**
     * @brief reinitialize data structures for total electrostatic potential solve.
     *
     * For Hartree electrostatic potential solve give an empty map to the atoms
     * parameter.
     *
     */
    void
    init(const unsigned int quadratureID, const bool isGL);


    /**
     * @brief set Veff and VeffExtPot for matrixFree AX
     *
     */
    void
    setVJxW(dftfe::utils::MemoryStorage<double, memorySpace> &VeffJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &VeffExtPotJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &VGGAJxW,
            dftfe::utils::MemoryStorage<double, memorySpace> &KPointJxW,
            const double                                      kSquareTimesHalf,
            const unsigned int                                kPointIndex);


    /**
     * @brief Compute A matrix multipled by x.
     *
     */
    void
    computeAXCheby(const T scalarHX, const T scalarY, const T scalarX);

    void
    computeAX(const T scalarHX, const T scalarY, const T scalarX);

    void
    overlapMatrixTimesX(const T    scalarOX,
                        const T    scalarY,
                        const T    scalarX,
                        const bool useApproximateMatrixEntries = true);

    void
    overlapInverseMatrixTimesX(const T    scalarOinvX,
                               const T    scalarY,
                               const T    scalarX,
                               const bool useApproximateMatrixEntries = true);

    void
    reshapeGlobalToBlock(dataTypes::number *__restrict__ eigenVector,
                         unsigned int totalNumberWaveFunctions,
                         bool         isXBlock = true,
                         bool         CVtoBCV  = true);

    void
    reshapeBlockToBlock(DataType *__restrict__ src,
                        bool isXBlock = true,
                        bool CVtoBCV  = true);

    void
    reshapeBlockToTempBlock(dataTypes::number *__restrict__ src,
                            bool CVtoBCV = true);

    void
    ApaBD(double *eigenValuesFiltered, T alpha);

    void
    computeResidual(std::vector<T> &      residualNormSquare,
                    const std::vector<T> &eigenValues,
                    unsigned int          jvec);

    void
    swap();

    void
    print();

    void
    setZero();

    void
    destroyJITKernels();

    const unsigned int d_nVectors, d_nBatch, d_nDofsPerCell, d_nQuadsPerCell;

  private:
    /**
     * @brief evaluate tensor contractions for LDA
     *
     */
    inline void
    evalHXStiffness(const unsigned int iCell);

    /**
     * @brief evaluate tensor contractions for LDA
     *
     */
    inline void
    evalHXLDA(const unsigned int iCell);

    /**
     * @brief evaluate tensor contractions for GGA
     *
     */
    inline void
    evalHXGGA(const unsigned int iCell);

    inline unsigned int
    getMultiVectorIndex(const unsigned int nodeIdx,
                        const unsigned int batchIdx) const;

    inline void
    applyCconjtransOnX(
      const dftfe::VectorizedArray<T, subBatchSize> *__restrict__ X,
      const unsigned int cellIdx);

    inline void
    applyAllReduceOnCconjtransX(const unsigned int batchIdx,
                                const bool         skipComm = true);

    inline void
    applyVOnCconjtransX(const bool flagCopyResultsToMatrix = true);

    inline void
    applyCOnVCconjtransX(
      dftfe::VectorizedArray<T, subBatchSize> *__restrict__ Xout,
      const unsigned int cellIdx);

    /**
     * @brief initialize optimized constraints.
     *
     */
    void
    initConstraints();

    void
    setupConstraints(const dealii::IndexSet &indexSet);

    enum operatorList
    {
      Stiffness = 1,
      LDA       = 2,
      GGA       = 3
    };

    const bool d_useDevice, d_isPseudopotential, d_hasNonlocalComponents,
      d_isLDA, d_isStiffness, d_isGammPoint;
    bool d_isGL;

    unsigned int d_nOwnedDofs, d_nRelaventDofs, d_nGhostDofs, d_nCells,
      d_kPointIndex, d_operator, d_nOMPThreads;

    static constexpr unsigned int d_quadODim = nQuadPointsPerDim / 2;
    static constexpr unsigned int d_quadEDim =
      nQuadPointsPerDim % 2 == 1 ? d_quadODim + 1 : d_quadODim;
    static constexpr unsigned int d_dofODim = nDofsPerDim / 2;
    static constexpr unsigned int d_dofEDim =
      nDofsPerDim % 2 == 1 ? d_dofODim + 1 : d_dofODim;

    std::array<T, d_quadEDim * d_dofEDim + d_quadODim * d_dofODim>
      nodalShapeFunctionValuesAtQuadPointsEO;
    std::array<T, 2 * d_quadODim * d_quadEDim>
                                     quadShapeFunctionGradientsAtQuadPointsEO;
    std::array<T, nQuadPointsPerDim> quadratureWeights;

    dealii::AlignedVector<dftfe::VectorizedArray<T, subBatchSize>> XBlock,
      YBlock, alignedVector, tempBlock, tempCellBlockNonLocal;
    dftfe::VectorizedArray<T, subBatchSize> *arrayV, *arrayW, *arrayX, *arrayY,
      *arrayZ;

    dftfe::utils::MemoryStorage<T, memorySpace> d_VeffJxW, d_VGGAJxW,
      d_KPointJxW;

    dftfe::utils::MemoryStorage<unsigned int, dftfe::utils::MemorySpace::HOST>
      d_singleVectorGlobalToLocalMap;
    dftfe::utils::MemoryStorage<T, dftfe::utils::MemorySpace::HOST>
      d_jacobianFactor, d_cellInverseMassVector, d_cellInverseSqrtMassVector;

    std::vector<std::vector<unsigned int>> d_constrainingNodeBuckets,
      d_constrainedNodeBuckets;
    std::vector<std::vector<T>> d_weightMatrixList,
      d_scaledInvMassWeightMatrixList, d_scaledInvSqrtMassWeightMatrixList;
    std::vector<T> d_inhomogenityList;
    dealii::AlignedVector<dftfe::VectorizedArray<T, subBatchSize>> d_temp,
      d_constrainingData, d_constrainedData;

#ifdef DFTFE_WITH_DEVICE
    std::unique_ptr<dftfe::MatrixFreeDevice<T,
                                            nDofsPerDim,
                                            nQuadPointsPerDim,
                                            std::is_same_v<T, double> ? 4 : 8>>
      d_MatrixFreeDevice;

    std::unique_ptr<utils::mpi::MPICommunicatorP2P<DataType, memorySpace>>
      d_mpiCommunicatorP2P;
#endif

    std::shared_ptr<
      dftfe::basis::FEBasisOperations<dataTypes::number,
                                      double,
                                      dftfe::utils::MemorySpace::HOST>>
      d_basisOperationsPtrHost;

    /// pointer to dealii MatrixFree object
    const dealii::MatrixFree<3, double> *d_matrixFreeDataPtr;

    /// pointer to dealii dealii::AffineConstraints<double> object
    const dealii::AffineConstraints<double> *d_constraintMatrixPtr;

    std::shared_ptr<dftfe::linearAlgebra::BLASWrapper<memorySpace>>
      d_BLASWrapperPtr;

    std::shared_ptr<AtomicCenteredNonLocalOperator<DataType, memorySpace>>
      d_ONCVnonLocalOperator;

    std::shared_ptr<dftfe::oncvClass<dataTypes::number, memorySpace>>
      d_oncvClassPtr;

    std::shared_ptr<AtomCenteredSphericalFunctionContainer>
      d_atomCenteredSphericalFunctionContainer;

    std::map<unsigned int,
             dealii::AlignedVector<dftfe::VectorizedArray<T, subBatchSize>>>
      d_sphericalFnTimesWavefunMatrix;

    std::vector<std::vector<std::vector<DataType>>> d_CMatrixEntriesConjugate,
      d_CMatrixEntriesTranspose;

    dftfe::linearAlgebra::MultiVector<DataType, memorySpace>
      d_ONCVNonLocalProjectorTimesVectorBlock;

    // std::vector<void *>             JITPointers;
    // std::vector<dgemm_jit_kernel_t> JITGemmKernels;

    std::shared_ptr<const dealii::Utilities::MPI::Partitioner>
      d_singleBatchPartitioner;

    dealii::ConditionalOStream pcout;
    const MPI_Comm             mpi_communicator;
    const unsigned int         n_mpi_processes;
    const unsigned int         this_mpi_process;
    std::vector<T>             tempGhostStorage, tempCompressStorage;
    std::vector<MPI_Request>   mpiRequestsGhost;
    std::vector<MPI_Request>   mpiRequestsCompress;
  };

} // namespace dftfe
#endif // matrixFree_H_
