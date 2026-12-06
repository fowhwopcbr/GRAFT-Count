"""Count metrics with one shared spatial partition convention."""

import torch


def game_error(prediction, points, divisions):
    """Per-image sum of absolute tile count errors (standard GAME).

    ``divisions`` is the number of partitions along each axis: 2 gives GAME(1),
    4 gives GAME(2). Integer tensor splitting also handles odd output grids.
    """
    error = prediction - points
    tiles = [
        tile.sum((1, 2, 3)).abs()
        for row in torch.tensor_split(error, divisions, dim=2)
        for tile in torch.tensor_split(row, divisions, dim=3)
    ]
    return torch.stack(tiles).sum(0)
