from typing import Optional
import torch

def groupwise_cumsum(data, condition, indices=None):
    if indices is None:
        indices = condition.cumsum(dim=0) - 1
    cumulative = data.cumsum(dim=0, dtype=data.dtype)
    grouped = cumulative[condition.roll(-1)].roll(1)
    grouped[:1] = 0
    return cumulative - grouped[indices]

def groupwise_sum(data, condition, combine_columns=True):
    if len(data.shape) == 1:
        data = data.unsqueeze(1)
    cumulative = torch.cumsum(data, dim=0, dtype=data.dtype)
    grouped = cumulative[condition.roll(-1)]
    subtracted = grouped - grouped.roll(1, dims=[0])
    subtracted[:1] = grouped[:1]
    if combine_columns:
        subtracted = subtracted.sum(dim=1, dtype=data.dtype)
    return subtracted

def row_number(condition, dtype):
    # Assume input is sorted by group then by value
    count_all = torch.arange(condition.shape[0],
        device=condition.device, dtype=dtype)
    return count_all - count_all[condition][condition.cumsum(dim=0) - 1]

def groupwise_shuffle(data, ids):
    return data[sort_rows(torch.stack([
        ids.to(dtype=torch.float),
        torch.rand(data.shape[0], device=data.device)
    ], dim=1), [0, 1], return_indices=True)]

def sort_rows(input_tensor, sort_order, return_indices=False):
    is_index_list = [isinstance(i, int) for i in sort_order]
    sort_order_copy = [input_tensor[:, i] if is_index else i
        for i, is_index in zip(sort_order, is_index_list)]
    indices = torch.arange(input_tensor.shape[0],
        device=input_tensor.device, dtype=torch.long)
    for i in range(len(sort_order_copy) -1, -1, -1):
        temp_indices = sort_order_copy[i].sort(stable=True).indices
        indices = indices[temp_indices]
        for j in range(i):
            sort_order_copy[j] = sort_order_copy[j][temp_indices]
    sorted_input_tensor = input_tensor[indices]
    if return_indices:
        output = indices
    else:
        output = ([input_tensor[indices]] + [i[indices] for i, is_index in
                zip(sort_order, is_index_list) if not is_index]
            if not all(is_index_list) else sorted_input_tensor)
    return output

def groupwise_random_sample(
    max_sample_id, n_samples, seed: Optional[int] = None):
    generator = None if seed is None else torch.Generator(
        device=n_samples.device).manual_seed(seed)
    ids = torch.arange(n_samples.shape[0],
        device=n_samples.device, dtype=torch.long)
    ids = ids[n_samples > 0]
    condition = torch.zeros(n_samples.sum(), dtype=torch.bool)
    if condition.shape[0]:
        condition[n_samples.cumsum(dim=0) % n_samples.sum()] = 1
    indices = (torch.rand(n_samples.sum(), generator=generator,
        device=n_samples.device) *
        max_sample_id[ids[condition.cumsum(dim=0) - 1]]).long()
    ids = ids[condition.cumsum(dim=0) - 1]
    return indices, ids

def groupwise_random_sample_without_replacement(
        max_sample_id, n_samples, seed: Optional[int] = None):
    generator = None if seed is None else torch.Generator(
        device=n_samples.device).manual_seed(seed)
    assert torch.all(n_samples <= max_sample_id)
    condition = torch.zeros(int((n_samples + 1).sum().item()),
        device=n_samples.device, dtype=torch.bool)
    condition[((n_samples + 1).cumsum(dim=0) % condition.shape[0]).long()] = 1
    indices = (torch.rand((condition.shape[0],),
        device=n_samples.device, generator=generator) *
        (max_sample_id / n_samples)[condition.cumsum(dim=0) - 1]
    ).ceil()
    indices = groupwise_cumsum(indices, condition) - 1
    max_indices = indices[condition.roll(-1)]
    indices = (indices * (max_sample_id / max_indices)[condition.cumsum(dim=0) - 1]
        ).round().to(torch.long)
    indices = indices[~condition.roll(-1)]
    condition = condition[~condition.roll(-1)]
    return indices, condition

def pairwise_sample_without_replacement(
        max_sample_id, n_samples, seed: Optional[int] = None):

    def triangular_numbers(x):
        # 0, 1, 3, 6, 10, 15, 21, 28, 36, ...
        return (x**2 + x) // 2

    def integer_inverse_function_of_the_triangular_numbers(x):
        # 1, 2, 2, 3, 3, 3, 4, 4, 4, 4, ...
        return (torch.sqrt(8 * x + 1) - 1) // 2 + 1

    # Returned samples may be less than `n_samples`
    assert (n_samples > 0).all()
    assert (max_sample_id > 1).all()
    max_pairwise_count = triangular_numbers(max_sample_id - 1)
    n_samples = torch.min(n_samples, max_pairwise_count)
    indices, condition = groupwise_random_sample_without_replacement(
        max_pairwise_count, n_samples, seed)
    b = integer_inverse_function_of_the_triangular_numbers(indices.double())
    pairwise_indices = torch.stack([
        b,
        indices - triangular_numbers(b.double() - 1)
    ], dim=1).long()
    return pairwise_indices, condition

def pairwise_sample_with_replacement(
        max_sample_id, n_samples, seed: Optional[int] = None):
    indices, condition = pairwise_sample_without_replacement(
        max_sample_id, n_samples, seed)
    ids = condition.cumsum(dim=0) - 1
    counts = groupwise_sum(torch.ones_like(indices[:, 0]), condition)
    n_samples_without_replacement = groupwise_sum(
        torch.ones_like(indices[:, 0]), condition)
    n_samples_to_fill = n_samples - n_samples_without_replacement
    fill_offsets, fill_ids = groupwise_random_sample(
        n_samples_without_replacement, n_samples_to_fill, seed)
    fill_indices = indices[(counts.cumsum(dim=0) % counts.sum()).roll(-1)[fill_ids] + fill_offsets]
    indices = torch.cat([indices, fill_indices])
    ids = torch.cat([ids, fill_ids])
    indices, ids = sort_rows(indices, [ids])
    condition = ids != ids.roll(1)
    condition[:1] = 1
    return indices, condition

def pairwise_sample_with_replacement_complete(
        max_sample_id, n_samples, seed: Optional[int] = None):
    assert (n_samples * 2 >= max_sample_id).all()
    padded_max_sample_id = max_sample_id + max_sample_id % 2
    condition = torch.zeros(padded_max_sample_id.sum(), device=n_samples.device, dtype=torch.bool)
    condition[padded_max_sample_id.cumsum(dim=0).roll(1) % padded_max_sample_id.sum()] = 1
    row_numbers = row_number(condition, torch.long)
    ids = condition.cumsum(dim=0) - 1
    sample_ids = groupwise_shuffle(row_numbers, ids)
    condition1 = sample_ids >= max_sample_id[ids]
    max_sample_id_is_odd = max_sample_id % 2 == 1
    condition1[condition] = condition1[condition] | ~max_sample_id_is_odd
    sample_ids[condition.roll(-1)], sample_ids[condition1] = sample_ids[condition1], sample_ids[condition.roll(-1)]
    max_sample_id_is_odd = max_sample_id_is_odd[ids]
    sample_ids[condition.roll(-1) & max_sample_id_is_odd] = sample_ids[condition & max_sample_id_is_odd]
    ids = ids[row_numbers < padded_max_sample_id[ids] // 2]
    sample_ids = sample_ids.reshape([sample_ids.shape[0] // 2, 2])
    n_samples_to_fill = n_samples - torch.ceil(max_sample_id / 2).to(max_sample_id.dtype)
    n_samples_to_fill_is_not_zero = n_samples_to_fill > 0
    fill_indices, fill_condition = pairwise_sample_with_replacement(
        max_sample_id[n_samples_to_fill_is_not_zero],
        n_samples_to_fill[n_samples_to_fill_is_not_zero])
    fill_ids = torch.arange(condition.sum(), device=condition.device)[
        n_samples_to_fill_is_not_zero][fill_condition.cumsum(dim=0) - 1]
    ids = torch.cat([ids, fill_ids])
    pairwise_indices = torch.cat([sample_ids, fill_indices])
    pairwise_indices, ids = sort_rows(pairwise_indices, [ids])
    condition = ids != ids.roll(1)
    ids[:1] = 1
    return pairwise_indices, condition

def select_and_recombine(population, population_ids, max_rank, n_pairs, n_children,
        n_subsets, min_subset_size, scoring_func, cluster_func, parent_condition, mutate_funcs=[],
        mask_funcs=[], loggers={}, state={}):
    assert (n_pairs * 2 >= max_rank * n_subsets).all()
    assert len(mutate_funcs) == len(mask_funcs)
    for mutate_func, mask_func in zip(mutate_funcs, mask_funcs):
        mask = mask_func(population=population, population_ids=population_ids,
            parent_condition=parent_condition, state=state)
        mask[parent_condition] = 0
        if mask.any():
            population[mask] = mutate_func(population=population, population_ids=population_ids,
                parent_condition=parent_condition, mask=mask, state=state)[mask]
        if 'mutate' in loggers:
            loggers['mutate'](None, population, None, None, state)
    # Score and cluster
    score = scoring_func(population)
    if 'mutate' in loggers:
        loggers['mutate'](None, population, score, parent_condition, state)
    condition = population_ids != population_ids.roll(1)
    condition[:1] = 1
    nodes, assigned_ids = cluster_func(population, condition)
    nodes, assigned_ids = sort_rows(nodes, [0, 1, assigned_ids])
    nodes, assigned_ids, score = sort_rows(nodes, [0, assigned_ids, score])
    if 'score' in loggers:
        loggers['score'](torch.cat([nodes, assigned_ids.unsqueeze(1)], dim=1), population, score)
    # Select top `rank` highest scoring hypotheses from population
    condition = ((nodes[:, 0] != nodes[:, 0].roll(-1)) |
        (assigned_ids != assigned_ids.roll(-1)))
    condition[-1] = 1
    rank = row_number(condition.flip([0]), max_rank.dtype).flip([0])
    nodes, _, score, rank = sort_rows(nodes, [0, 1, assigned_ids, score, rank])
    condition = (nodes[:, 0] != nodes[:, 0].roll(1))
    condition[0] = 1
    condition = rank < max_rank[condition.cumsum(dim=0) - 1]
    score = score[condition]
    indices = nodes[:, 1][condition].long()
    population = population[indices]
    population_ids = population_ids[indices]
    # Choose which hypotheses to recombine
    condition = population_ids != population_ids.roll(1)
    condition[0] = 1
    max_sample_id = groupwise_sum(torch.ones_like(population_ids), condition)
    indices, condition = pairwise_sample_with_replacement_complete(
        max_sample_id=max_sample_id,
        n_samples=n_pairs,
    )
    # Create children for each pair of hypotheses:
    # Move top scorers down and rightmost
    indices = indices[
        torch.arange(indices.shape[0], device=population.device).repeat_interleave(2),
        score[indices].sort(dim=1).indices.flatten()
    ].reshape(indices.shape[0], 2)
    indices = indices[score[indices[:, 1]].sort().indices]
    # Assign population IDs and parent positions
    indices = indices.flatten()
    condition1 = torch.zeros((n_pairs * (n_children + 2)).sum(), device=population.device, dtype=torch.bool)
    condition1[(n_pairs * (n_children + 2)).cumsum(dim=0) % condition1.shape[0]] = 1
    population_ids = condition1.to(dtype=max_rank.dtype).cumsum(dim=0) - 1
    parent_condition = row_number(condition1, max_rank.dtype) % (n_children + 2)[
        condition1.to(dtype=max_rank.dtype).cumsum(dim=0) - 1] == 0
    # Expand the population to duplicate children of each bottom-most parent
    indices = indices[(parent_condition | parent_condition.roll(1)).cumsum(dim=0) - 1]
    population = population[indices]
    score = score[indices]
    parent_condition |= parent_condition.roll(1)
    return population, population_ids, parent_condition, score
