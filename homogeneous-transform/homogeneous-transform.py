import numpy as np

def apply_homogeneous_transform(T: list, points: list) -> np.ndarray:
    """
    Returns transformed points with shape (3,) or (N, 3).
    """

    T=np.asarray(T,dtype=float)
    points=np.asarray(points,dtype=float)
    # Remember original input format
    single_point = points.ndim == 1
    # Reshape single point into a batch
    if single_point:
        points=points.reshape(1,3)
    # Extract rotation and translation
    R=T[:3,:3]
    t=T[:3,3]
    # Apply transformation
    transformed=points@R.T+t
    # Restore original shape
    if single_point:
        transformed=transformed[0]

    return transformed
    