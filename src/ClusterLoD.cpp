#include "ClusterLoD.h"
#include "MemoryManager.h"
#define CLUSTERLOD_IMPLEMENTATION
#include <meshoptimizer.h>
#include <meshoptimizer/demo/clusterlod.h>
#include "CuRastSettings.h"

struct ClusterLodContext {
	Mesh* mesh;
	unsigned int* groupIndeces = nullptr;
	/// @brief Watch out: This GPU pointer is still empty, but will be filled with the indeces from groupIndeces.
	CUdeviceptr cptr_groupIndeces = 0;
	size_t groupIndecesCount = 0;

	vector<ClodGroup> clod_groups;
	vector<ClodCluster> clod_clusters;
	vector<ClodNode> clod_nodes;

	/// @brief Only stored for building the traversal hierarchy later on.
	std::vector<clodGroup> groups;
	int maxLodLevel = 0;
};

// callback used by mesoptimizer's clusterlod generator to provide the result cluster group for further processing.
int clodGroupOutput(void* output_context, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	ClusterLodContext* context = reinterpret_cast<ClusterLodContext*>(output_context);
	Mesh* mesh = context->mesh;
	std::cout << "[LoD " << group.depth << "] Cluster group " << context->clod_groups.size() << ": Processing " << cluster_count << " clusters\n";
	/*if (group.depth == 7) {
		for (int cluster_index = 0; cluster_index < cluster_count; cluster_index++) {
			auto cluster = clusters[cluster_index];
			memcpy(context->groupIndeces + context->groupIndecesCount, cluster.indices, cluster.index_count * sizeof(unsigned int));
			context->groupIndecesCount = context->groupIndecesCount + cluster.index_count;
		}
	}*/

	context->groups.push_back(group);
	context->maxLodLevel = std::max(context->maxLodLevel, group.depth);

	ClodGroup cGroup = {};
	cGroup.bounds = {};
	cGroup.bounds.center = { group.simplified.center[0], group.simplified.center[1], group.simplified.center[2]};
	cGroup.bounds.radius = group.simplified.radius;
	cGroup.bounds.error = group.simplified.error;
	cGroup.level = group.depth; // TODO: We might need to reverse that
	cGroup.clusters_index = context->clod_clusters.size();
	cGroup.clusters_size = cluster_count;
	context->clod_groups.push_back(cGroup);

	for (int cluster_index = 0; cluster_index < cluster_count; cluster_index++) {
		auto cluster = clusters[cluster_index];


		ClodCluster cCluster = {};
		cCluster.bounds = {};
		cCluster.bounds.center = { cluster.bounds.center[0], cluster.bounds.center[1], cluster.bounds.center[2] };
		cCluster.bounds.radius = cluster.bounds.radius;
		cCluster.bounds.error = cluster.bounds.error;
		cCluster.group_index = cluster.refined;
		// Copy indeces right away into CPU buffer, but point into GPU array already.
		memcpy(context->groupIndeces + context->groupIndecesCount, cluster.indices, cluster.index_count * sizeof(unsigned int));
		cCluster.indices = (uint32_t*)(context->cptr_groupIndeces) + context->groupIndecesCount;
		cCluster.indices_size = cluster.index_count;
		context->clod_clusters.push_back(cCluster);

		context->groupIndecesCount = context->groupIndecesCount + cluster.index_count;
	}

	return context->clod_groups.size() - 1;
}

Mesh ClusterLodMeshFactory::createClusterLod(Mesh& mesh) {
	if (CuRastSettings::disableClod) {
		std::cout << "CLOD generation is disabled." << std::endl;
		return mesh;
	}

	if (mesh.compressed)
	{
		std::cout << "It is not supported yet to generate Clods from compressed data." << std::endl;
		return {};
	}

	const clodConfig& config = clodDefaultConfig(CLUSTER_SIZE);

	CudaVirtualMemory* memory = MemoryManager::allocVirtualCuda(40'000'000'000, "glb memory");

	mesh.use_clod = true;

	clodMesh clodmesh = {};
	clodmesh.vertex_positions_stride = sizeof(glm::vec3);
	clodmesh.vertex_count = mesh.numVertices;
	size_t positions_size = clodmesh.vertex_count * clodmesh.vertex_positions_stride;
	float* vertex_positions = reinterpret_cast<float*>(malloc(positions_size));
	CUresult result = cuMemcpyDtoH(vertex_positions, mesh.cptr_position, positions_size);
	CURuntime::assertCudaSuccess(result);
	clodmesh.vertex_positions = vertex_positions;

	clodmesh.index_count = mesh.numTriangles * 3;
	size_t index_size = clodmesh.index_count * sizeof(unsigned int);
	unsigned int* indices = reinterpret_cast<unsigned int*>(malloc(index_size));
	result = cuMemcpyDtoH(indices, mesh.cptr_indices, index_size);
	CURuntime::assertCudaSuccess(result);
	clodmesh.indices = indices;

	clodmesh.attribute_count = 0;

	ClusterLodContext* context = new ClusterLodContext();
	context->mesh = &mesh;
	// Use double the amount of indeces, as this is the max cap of the lod build
	context->groupIndeces = reinterpret_cast<unsigned int*>(malloc(index_size * sizeof(unsigned int) * 2));
	context->groupIndecesCount = 0;
	context->cptr_groupIndeces = memory->cptr;

	clodBuild(config, clodmesh, context, clodGroupOutput);

	mesh.clod_levels = context->maxLodLevel + 1;

	// first get bound for traversal nodes
	const size_t node_children_count = 8;
	auto node_bound = clodBuildHierarchyBound(context->groups.size(), node_children_count, context->maxLodLevel + 1);
	vector<clodNode> nodes(node_bound);
	auto node_count = clodBuildHierarchy(nodes.data(), context->groups.data(), context->groups.size(), node_children_count, context->maxLodLevel + 1);
	nodes.resize(node_count);
	for (int i = 0; i < nodes.size(); i++) {
		ClodNode cNode = {};
		cNode.bounds = {};
		cNode.bounds.center = { nodes[i].bounds.center[0], nodes[i].bounds.center[1], nodes[i].bounds.center[2] };
		cNode.bounds.radius = nodes[i].bounds.radius;
		cNode.bounds.error = nodes[i].bounds.error;
		cNode.group_index = nodes[i].group;
		cNode.first_child_index = nodes[i].child_offset;
		cNode.child_count = nodes[i].child_count;
		context->clod_nodes.push_back(cNode);
	}
	
	memory->commit(context->groupIndecesCount * sizeof(unsigned int));
	memory->memcopyHtoD(0, context->groupIndeces, context->groupIndecesCount * sizeof(unsigned int));

	auto cluster_count = context->clod_clusters.size();
	CudaVirtualMemory* cvm_clusters = MemoryManager::allocVirtualCuda(cluster_count * sizeof(ClodCluster), "clusters");
	cvm_clusters->commit(cluster_count * sizeof(ClodCluster));
	cuMemcpyHtoDAsync(cvm_clusters->cptr, context->clod_clusters.data(), cluster_count * sizeof(ClodCluster), 0);
	mesh.clod_clusters = cvm_clusters->cptr;
	mesh.clod_cluster_count = cluster_count;

	auto group_count = context->clod_groups.size();
	CudaVirtualMemory* cvm_groups = MemoryManager::allocVirtualCuda(group_count * sizeof(ClodGroup), "groups");
	cvm_groups->commit(group_count * sizeof(ClodGroup));
	cuMemcpyHtoDAsync(cvm_groups->cptr, context->clod_groups.data(), group_count * sizeof(ClodGroup), 0);
	mesh.clod_groups = cvm_groups->cptr;
	mesh.clod_group_count = group_count;

	CudaVirtualMemory* cvm_nodes = MemoryManager::allocVirtualCuda(node_count * sizeof(ClodNode), "nodes");
	cvm_nodes->commit(node_count * sizeof(ClodNode));
	cuMemcpyHtoDAsync(cvm_nodes->cptr, context->clod_nodes.data(), node_count * sizeof(ClodNode), 0);
	mesh.clod_nodes = cvm_nodes->cptr;
	mesh.clod_node_count = node_count;

	// Todo: we only need to alloc as much as we need for LOD0.
	CUdeviceptr visible_cluster_indices_ptr = MemoryManager::alloc(cluster_count * sizeof(uint32_t), "visible_cluster_indices");
	mesh.cptr_visible_cluster_indices = visible_cluster_indices_ptr;

	mesh.cptr_clod_indices = memory->cptr;
	// Remove if you don't wanna debug see this
	mesh.cptr_indices = memory->cptr;
	mesh.numTriangles = context->groupIndecesCount / 3;
	std::cout << "Done with total triangle count " << mesh.numTriangles << '\n';

	free(vertex_positions);
	free(indices);

	return mesh;
}