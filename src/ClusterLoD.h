#pragma once
#include <vector>
#include "scene/Mesh.h"
#include "kernels/HostDeviceInterface.h"

struct ClusterLodContext {
	Mesh* mesh;
	unsigned int* groupIndeces = nullptr;
	size_t groupIndecesCount = 0;
};

class ClusterLodMeshFactory {
public:
	static Mesh createClusterLod(Mesh& mesh);
};