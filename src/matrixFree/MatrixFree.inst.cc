constexpr bool isComplex =
  std::is_same_v<dataTypes::number, std::complex<double>>;

constexpr int batchSizeDeviceFP32    = 8;
constexpr int subBatchSizeDeviceFP32 = 8;

constexpr int batchSizeDeviceFP64    = 4;
constexpr int subBatchSizeDeviceFP64 = 4;

constexpr int batchSizeHostFP32    = isComplex ? 16 : 32;
constexpr int subBatchSizeHostFP32 = 16;

constexpr int batchSizeHostFP64    = isComplex ? 8 : 16;
constexpr int subBatchSizeHostFP64 = 8;

#ifdef DFTFE_WITH_DEVICE
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 4,
                                 4,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 5,
                                 5,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 6,
                                 6,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 7,
                                 7,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 8,
                                 8,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 9,
                                 9,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;

template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 4,
                                 6,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 6,
                                 8,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 7,
                                 9,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 8,
                                 10,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 9,
                                 11,
                                 batchSizeDeviceFP32,
                                 subBatchSizeDeviceFP32>;

template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 4,
                                 4,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 5,
                                 5,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 6,
                                 6,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 7,
                                 7,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 8,
                                 8,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 9,
                                 9,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;

template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 4,
                                 6,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 6,
                                 8,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 7,
                                 9,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 8,
                                 10,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::DEVICE,
                                 9,
                                 11,
                                 batchSizeDeviceFP64,
                                 subBatchSizeDeviceFP64>;
#endif

template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 4,
                                 4,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 5,
                                 5,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 6,
                                 6,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 7,
                                 7,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 8,
                                 8,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 9,
                                 9,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 10,
                                 10,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;

template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 4,
                                 6,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 6,
                                 8,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 7,
                                 9,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 8,
                                 10,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;
template class dftfe::MatrixFree<float,
                                 dftfe::utils::MemorySpace::HOST,
                                 9,
                                 11,
                                 batchSizeHostFP32,
                                 subBatchSizeHostFP32>;

template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 4,
                                 4,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 5,
                                 5,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 6,
                                 6,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 7,
                                 7,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 8,
                                 8,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 9,
                                 9,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 10,
                                 10,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;

template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 4,
                                 6,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 6,
                                 8,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 7,
                                 9,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 8,
                                 10,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
template class dftfe::MatrixFree<double,
                                 dftfe::utils::MemorySpace::HOST,
                                 9,
                                 11,
                                 batchSizeHostFP64,
                                 subBatchSizeHostFP64>;
