#define CUB_DISABLE_BF16_SUPPORT

// === required by GLM ===
#define GLM_FORCE_CUDA
#define GLM_FORCE_NO_CTOR_INIT
#define CUDA_VERSION 12000
namespace std {
	using size_t = ::size_t;
};
// =======================

// #include <curand_kernel.h>
#include <cooperative_groups.h>
#include <cooperative_groups/memcpy_async.h>

#include "./libs/glm/glm/glm.hpp"
#include "./libs/glm/glm/gtc/matrix_transform.hpp"
#include "./libs/glm/glm/gtc/matrix_access.hpp"
#include "./libs/glm/glm/gtx/transform.hpp"
#include "./libs/glm/glm/gtc/quaternion.hpp"

#include "./utils.cuh"
#include "./HostDeviceInterface.h"
#include "../BitEdit.h"
#include "./rasterization_helpers.cuh"

using glm::ivec2;
using glm::i8vec4;
using glm::vec4;

void check_clod_group(
	const ClodTraversalArgs args,
	const CMesh& sh_mesh,
	int meshIndex,
	const mat4& worldView,
	int triangleIndex,
	int instanceIndex,
	const ClodGroup& group
) {

}

extern "C" __global__
void kernel_traverse_clod_groups(ClodTraversalArgs args) {
	auto grid = cg::this_grid();
	auto block = cg::this_thread_block();

	// Initialize gridwide state
	if (grid.thread_rank() == 0) {
		*args.processed_meshes = 0;
		*args.processed_groups = 0;
		*args.active_clusters_size = 0;
	}

	// Initialize block state
	__shared__ int sh_cummulativeGroupIndex; // Over all meshes
	__shared__ int sh_groupIndex; // only within the current mesh
	__shared__ int sh_meshIndex;
	__shared__ CMesh sh_mesh;

	if (block.thread_rank() == 0) {
		sh_cummulativeGroupIndex = 0;
		sh_groupIndex = 0;
		sh_meshIndex = 0;
		sh_mesh = args.meshes[0];
	}

	grid.sync();

	// LOOP THROUGH GROUPS
	while (true) {
		// Claim Work
		block.sync();
		if (block.thread_rank() == 0) {
			uint32_t next = atomicAdd(args.processed_groups, 1);
			sh_cummulativeGroupIndex = next - 1;
			sh_groupIndex = 0;

			// Next group is outside of current mesh.
			// Advance through meshes to the one containing the next group
			while (sh_blockLocalBatchIndex >= sh_mesh.group_count) {
				sh_meshIndex++;

				if constexpr (INSTANCING == Instancing::NO) {
					// Treats list of instances as list of meshes
					if (sh_meshIndex >= args.numInstances) break;
					sh_blockLocalBatchIndex -= numBatchesInMesh;
					sh_mesh = args.instances[sh_meshIndex];
					numBatchesInMesh = (sh_mesh.numTriangles + TRIANGLES_PER_SWEEP - 1) / TRIANGLES_PER_SWEEP;
				}
				else if constexpr (INSTANCING == Instancing::YES) {
					if (sh_meshIndex >= args.numMeshes) break;
					sh_blockLocalBatchIndex -= numBatchesInMesh;
					sh_mesh = args.meshes[sh_meshIndex];
					numBatchesInMesh = (sh_mesh.numTriangles + TRIANGLES_PER_SWEEP - 1) / TRIANGLES_PER_SWEEP;
				}
			}
		}
		block.sync();
	}
}