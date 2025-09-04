import numpy as np

def compute_vertex_normals(vertices, faces):
    """
    Compute vertex normals from vertices and faces using angle-weighted average.

    Parameters
    ----------
    vertices : (n, 3) array
    faces    : (m, 3) array

    Returns
    -------
    vertex_normals : (n, 3) array
    """
    face_normals = compute_face_normals(vertices, faces)
    face_angles  = compute_face_angles(vertices, faces)
    vertex_normals = weighted_vertex_normals(vertices.shape[0], faces,
                                             face_normals, face_angles)
    return vertex_normals

def compute_face_normals(vertices, faces):
    """
    Compute face normals via cross product.
    """
    tris = vertices[faces]                      # (m, 3, 3)
    a = tris[:, 1] - tris[:, 0]                 # (m, 3)
    b = tris[:, 2] - tris[:, 0]                 # (m, 3)
    crosses = np.cross(a, b)                    # (m, 3)
    norms = np.linalg.norm(crosses, axis=1, keepdims=True)
    norms[norms == 0] = 1                       # 避免除以 0
    return crosses / norms

def compute_face_angles(vertices, faces):
    """
    Compute the three internal angles of every triangle.
    Returns (m, 3) array of angles in radians.
    """
    tris = vertices[faces]
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]

    e0 = v1 - v0          # a
    e1 = v2 - v1          # b
    e2 = v0 - v2          # c

    def angle(u, v):
        denom = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        denom[denom == 0] = 1
        cos_vals = np.clip(np.sum(u * v, axis=1) / denom, -1.0, 1.0)
        return np.arccos(cos_vals)

    angles = np.zeros((len(faces), 3))
    angles[:, 0] = angle(-e0,  e2)  
    angles[:, 1] = angle(-e1,  e0)  
    angles[:, 2] = angle(-e2,  e1)
    return angles

def weighted_vertex_normals(vertex_count, faces, face_normals, face_angles):
    """
    Accumulate face normals into vertices using angle weights.
    """
    vertex_normals = np.zeros((vertex_count, 3))

    face_idx = np.repeat(np.arange(len(faces)), 3)      # (m*3,)
    vertex_idx = faces.ravel()                          # (m*3,)
    weights = face_angles.ravel()                       # (m*3,)

    contrib = face_normals[face_idx] * weights[:, np.newaxis]  # (m*3, 3)
    np.add.at(vertex_normals, vertex_idx, contrib)

    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vertex_normals /= norms
    return vertex_normals
if __name__ == "__main__":
    vertices = np.array([[0.0, 0.0, 0.0],
                         [1.0, 0.0, 0.0],
                         [0.0, 1.0, 0.0],
                         [0.0, 0.0, 1.0]])
    faces = np.array([[0, 1, 2],
                      [0, 2, 3]])

    vertex_normals = compute_vertex_normals(vertices, faces)
    print("Vertex Normals:")
    print(vertex_normals)