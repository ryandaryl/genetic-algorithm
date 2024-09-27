import torch

from utils import select_and_recombine


device_dtype = {
    "device": "cpu",
    "dtype": torch.int64,
}
population_shape = [12, 10]
population = torch.arange(population_shape[1], **device_dtype).repeat(
    [population_shape[0], 1]
) % (population_shape[1] // 2) >= torch.arange(
    population_shape[0] // 2, **device_dtype
).repeat(2).unsqueeze(1)
population[: population_shape[0] // 2, population_shape[1] // 2 :] = False
population[population_shape[0] // 2 :, : population_shape[1] // 2] = False
print(population)
population_ids = torch.zeros(population_shape[0], **device_dtype)
parent_condition = (
    torch.arange(population_shape[0], **device_dtype) % (population_shape[0] // 2) < 2
)
scoring_func = lambda x: x.sum(dim=1)
cluster_func = lambda features, condition: (
    torch.stack(
        [
            torch.zeros(features.shape[0], **device_dtype),
            torch.arange(features.shape[0], **device_dtype),
        ],
        dim=1,
    ),
    torch.arange(features.shape[0], **device_dtype) // (features.shape[0] // 2),
)
cluster_func(population, population_ids == 0)


select_and_recombine(
    population=population,
    population_ids=population_ids,
    max_rank=torch.tensor([3]),
    n_pairs=torch.tensor([3]),
    n_children=torch.tensor([3]),
    n_subsets=torch.tensor([2]),
    min_subset_size=[torch.tensor([2])],
    scoring_func=scoring_func,
    cluster_func=cluster_func,
    parent_condition=parent_condition,
)
