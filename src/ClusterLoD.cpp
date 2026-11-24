#include "ClusterLoD.h"
#include "MemoryManager.h"
#define CLUSTERLOD_IMPLEMENTATION
#include <meshoptimizer.h>
#include <meshoptimizer/demo/clusterlod.h>

// callback used by mesoptimizer's clusterlod generator to provide the result cluster group for further processing.
int clodGroupOutput(void* output_context, clodGroup group, const clodCluster* clusters, size_t cluster_count)
{
	ClusterLodContext* context = reinterpret_cast<ClusterLodContext*>(output_context);
	Mesh* mesh = context->mesh;
	std::cout << "[LoD " << group.depth << "] Cluster group " << mesh->groups.size() << ": Processing " << cluster_count << " clusters\n";
	/*if (group.depth == 7) {
		for (int cluster_index = 0; cluster_index < cluster_count; cluster_index++) {
			auto cluster = clusters[cluster_index];
			memcpy(context->groupIndeces + context->groupIndecesCount, cluster.indices, cluster.index_count * sizeof(unsigned int));
			context->groupIndecesCount = context->groupIndecesCount + cluster.index_count;
		}
	}*/

	ClodGroup cGroup = {};
	cGroup.bounds = {};
	cGroup.bounds.center = { group.simplified.center[0], group.simplified.center[1], group.simplified.center[2]};
	cGroup.bounds.radius = group.simplified.radius;
	cGroup.bounds.error = group.simplified.error;
	cGroup.level = group.depth; // TODO: We might need to reverse that
	cGroup.clusters_index = mesh->clusters.size();
	cGroup.clusters_size = cluster_count;
	mesh->groups.push_back(cGroup);

	auto current_offset = mesh->clusters.size();
	for (int cluster_index = 0; cluster_index < cluster_count; cluster_index++) {
		auto cluster = clusters[cluster_index];

		// Copy indeces right away into CUDA indeces buffer
		memcpy(context->groupIndeces + context->groupIndecesCount, cluster.indices, cluster.index_count * sizeof(unsigned int));
		context->groupIndecesCount = context->groupIndecesCount + cluster.index_count;

		ClodCluster cCluster = {};
		cCluster.bounds = {};
		cGroup.bounds.center = { cluster.bounds.center[0], cluster.bounds.center[1], cluster.bounds.center[2] };
		cCluster.bounds.radius = cluster.bounds.radius;
		cCluster.bounds.error = cluster.bounds.error;
		cCluster.group_index = cluster.refined;
		// TODO: Watch out, this is still on the CPU and does will break on GPU!
		cCluster.indices = context->groupIndeces + context->groupIndecesCount;
		cCluster.indices_size = cluster.index_count;
		mesh->clusters.push_back(cCluster);
	}

	return mesh->groups.size() - 1;
}

Mesh ClusterLodMeshFactory::createClusterLod(Mesh& mesh) {
	if (mesh.compressed)
	{
		std::cout << "It is not supported yet to generate Clods from compressed data." << std::endl;
		return {};
	}

	const clodConfig& config = clodDefaultConfig(256);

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

	clodBuild(config, clodmesh, context, clodGroupOutput);

	CudaVirtualMemory* memory = MemoryManager::allocVirtualCuda(40'000'000'000, "glb memory");
	memory->commit(context->groupIndecesCount * sizeof(unsigned int));
	memory->memcopyHtoD(0, context->groupIndeces, context->groupIndecesCount * sizeof(unsigned int));

	mesh.cptr_clod_indices = memory->cptr;
	// Remove if you don't wanna debug see this
	mesh.cptr_indices = memory->cptr;
	mesh.numTriangles = context->groupIndecesCount / 3;
	std::cout << "Done with total triangle count " << mesh.numTriangles << '\n';

	free(vertex_positions);
	free(indices);

	return mesh;
}