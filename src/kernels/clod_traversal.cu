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

float computeUniformScale(mat4 transform)
{
  return max(max(length(vec3(transform[0])), length(vec3(transform[1]))), length(vec3(transform[2])));
}

bool testForTraversal(mat4 instanceToEye, float uniformScale, ClodSphereBounds bounds, float errorScale)
{
	vec3  boundingSpherePos = bounds.center;
	float minDistance       = 0.0f; // min distance
	float sphereDistance    = length(vec3(instanceToEye * vec4(boundingSpherePos, 1.0f)));
	float errorDistance     = max(minDistance, sphereDistance - bounds.radius * uniformScale);
	float errorOverDistance = bounds.error * uniformScale / errorDistance;

	// error is over threshold, we are coarse enough
	float errorOverDistanceThreshold = 1.0f; // TODO: make setting
	return errorOverDistance > errorOverDistanceThreshold * errorScale;
}

extern "C" __global__
void kernel_traverse_clod_groups(ClodTraversalArgs args) {
	auto block = cg::this_thread_block();

	// TODO: Initialize gridwide state
	/*if (grid.thread_rank() == 0) {
		*args.processed_meshes = 0;
		*args.processed_groups = 0;
		*args.active_clusters_size = 0;
	}*/

	// Initialize block state
	__shared__ CMesh sh_mesh;
	__shared__ int* sh_node_queue;
	__shared__ int sh_node_queue_size;
	__shared__ int sh_node_queue_next;

	if (block.thread_rank() == 0) {
		sh_mesh = args.meshes[blockIdx.x];

		sh_node_queue_next = 0;
		if (sh_mesh.use_clod) {
			sh_node_queue = new int[sh_mesh.node_count];
			sh_node_queue_size = sh_mesh.clod_levels;
			for (int i = 0; i < sh_node_queue_size; i++) {
				sh_node_queue[i] = i;
			}
		}
	}

	mat4 view = args.target.view * sh_mesh.world;
	float uniform_scale = computeUniformScale(view);
	float error_scale = 1.0f;

	//__syncthreads();
	// for now, just let one thread do the work.
	if (block.thread_rank() != 0)
		return;

	if (!sh_mesh.use_clod)
		return;

	// LOOP THROUGH NODES
	while (sh_node_queue_next < sh_node_queue_size) {
		int queue_index = atomicAdd(&sh_node_queue_next, 1);
		ClodNode node = sh_mesh.clod_nodes[sh_node_queue[queue_index]];

		// Check node bounds against frustum
		if (testForTraversal(view, uniform_scale, node.bounds, error_scale)) {
			// Either node is leaf (so, contains a group), or contains more nodes
			if (node.group_index >= 0) {
				ClodGroup& group = sh_mesh.groups[node.group_index];
				for (int i = 0; i < group.clusters_size; i++) {
					ClodCluster& cluster = sh_mesh.clusters[group.clusters_index + i];

					// select if there is no finer group
					bool selected = cluster.group_index < 0;
					if (!selected) {
						// check if finer group needs traversal; If it does, we do not select this cluster
						ClodGroup& finer_group = sh_mesh.groups[cluster.group_index];
						selected = !testForTraversal(view, uniform_scale, finer_group.bounds, error_scale);
					}

					if (selected) {
						int cluster_index = atomicAdd(args.active_clusters_size, 1);
						// TODO: make more beautiful, this is a bit hacky to get the proper pointers
						args.active_clusters[cluster_index].mesh = &args.meshes[blockIdx.x];
						args.active_clusters[cluster_index].cluster = &cluster;
						int cluster_index_in_mesh = atomicAdd(&args.meshes[blockIdx.x].clod_visible_clusters, 1);
						sh_mesh.clod_visible_cluster_indeces[cluster_index_in_mesh] = group.clusters_index + i;
					}
				}
			} else {
				// Enqueue all other nodes
				int queue_size = atomicAdd(&sh_node_queue_size, node.child_count);
				for (int i = 0; i < node.child_count; i++) {
					sh_node_queue[queue_size + i] = node.first_child_index + i;
				}
			}
		}
	}

	if (block.thread_rank() == 0) {
		delete[] sh_node_queue;
	}
}