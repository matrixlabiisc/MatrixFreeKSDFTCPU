#include <fstream>
#include <iostream>
#include <vector>
#include <cmath>

int main() {
	std::fstream fileCM("eigenVectorsFlattened_CM.txt");
	std::fstream fileMF("eigenVectorsFlattened_MF.txt");

	std::string str;
	double temp = 0, norm = 0;

	std::vector<double> vecCM, vecMF;

	while (std::getline(fileCM, str)) {
		temp = std::stod(str);
		vecCM.push_back(temp);
	}

	while (std::getline(fileMF, str)) {
		temp = std::stod(str);
		vecMF.push_back(temp);
	}

	for (int idx = 0; idx < vecMF.size(); idx++) {
		temp = vecCM[idx] - vecMF[idx];
		norm += temp * temp;
	}

	std::cout << "Norm diff: " << std::sqrt(norm) << std::endl;

	return 0;
}
