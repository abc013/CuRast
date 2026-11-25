#pragma once
#include <vector>
#include "scene/Mesh.h"
#include "kernels/HostDeviceInterface.h"

class ClusterLodMeshFactory {
public:
	static Mesh createClusterLod(Mesh& mesh);
};