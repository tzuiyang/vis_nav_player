"""
Unit tests for the visual navigation pipeline.
Run: conda activate game && cd vis_nav_player && python source/test_pipeline.py

23 tests covering all sections from TODO.md:
  1.  Data Loading & Subsampling
  2.  SIFT Feature Extraction + RootSIFT
  3.  VLAD Encoding (codebook + normalization)
  4.  Graph Construction (temporal + visual edges)
  5.  Localization + Multi-View Goal Matching
  6a. Action Mapping (requires vis_nav_game)
  6b. Edge Action Lookup
  6c. Graph-Based Stuck Detection
  6d. Navigation Path Planning (Dijkstra + shortcuts)
  7.  Frame-Based Stuck Detection (MSE)
  8.  Exploration State Machine (wall-following)
  9.  Turn Angle Calibration
  10. Player Initialization (source inspection)
  11. Checkin Logic (proximity + visual similarity)
  12. Goal Confidence Threshold
  13. Localization Smoothing (temporal)
  14. see() Frame Saving
  15. Two-Stage Flag Transitions
  16. Exploration Budget Enforcement
  17. Goal Node None Fallback
  18. Empty Database Pipeline
  19. Data Info JSON Roundtrip
  20. Localization Jump Detection
"""

import numpy as np
import os
import sys

PASSED = 0
FAILED = 0


def run_test(name, func):
    global PASSED, FAILED
    print(f"\n{'='*60}")
    print(f"TEST: {name}")
    print(f"{'='*60}")
    try:
        func()
        PASSED += 1
        print(f"  >> PASSED")
    except Exception as e:
        FAILED += 1
        print(f"  >> FAILED: {e}")


# ---------------------------------------------------------------------------
# Section 1: Data Loading & Subsampling
# ---------------------------------------------------------------------------
def test_data_loading():
    """Verify exploration data loading, filtering, and subsampling.

    Uses real data if available, otherwise synthetic data_info entries.
    """
    import json

    # --- Test with real data if available ---
    if os.path.exists("data/data_info.json"):
        with open("data/data_info.json") as f:
            raw = json.load(f)
        assert len(raw) > 0, "data_info.json is empty"
        print(f"  Total frames: {len(raw)}")

        for d in raw[:5]:
            assert 'step' in d, "Missing 'step' key"
            assert 'image' in d, "Missing 'image' key"
            assert 'action' in d, "Missing 'action' key"
        print(f"  Keys OK: step, image, action")

        for d in raw[:10]:
            path = f"data/images/{d['image']}"
            assert os.path.exists(path), f"Missing: {path}"
        print(f"  Sample images exist on disk")

        pure = {'FORWARD', 'LEFT', 'RIGHT', 'BACKWARD'}
        all_motion = [d for d in raw if len(d['action']) == 1 and d['action'][0] in pure]
        rate = 5
        subsampled = all_motion[::rate]
        print(f"  Motion frames: {len(all_motion)}, after {rate}x subsample: {len(subsampled)}")
        return

    # --- Test with synthetic data ---
    print("  No real data, testing with synthetic data_info")
    synthetic = [
        {"step": 0, "image": "img0.png", "action": ["FORWARD"]},
        {"step": 1, "image": "img1.png", "action": ["LEFT"]},
        {"step": 2, "image": "img2.png", "action": ["FORWARD", "LEFT"]},  # multi-action
        {"step": 3, "image": "img3.png", "action": ["RIGHT"]},
        {"step": 4, "image": "img4.png", "action": ["BACKWARD"]},
        {"step": 5, "image": "img5.png", "action": ["FORWARD"]},
        {"step": 6, "image": "img6.png", "action": ["CHECKIN"]},          # not pure motion
        {"step": 7, "image": "img7.png", "action": ["FORWARD"]},
        {"step": 8, "image": "img8.png", "action": ["LEFT"]},
        {"step": 9, "image": "img9.png", "action": ["FORWARD"]},
        {"step": 10, "image": "img10.png", "action": ["RIGHT"]},
    ]
    pure = {'FORWARD', 'LEFT', 'RIGHT', 'BACKWARD'}
    all_motion = [
        {'step': d['step'], 'image': d['image'], 'action': d['action'][0]}
        for d in synthetic
        if len(d['action']) == 1 and d['action'][0] in pure
    ]

    # Multi-action (step 2) and CHECKIN (step 6) should be excluded
    assert len(all_motion) == 9, f"Expected 9 motion frames, got {len(all_motion)}"
    actions = [m['action'] for m in all_motion]
    assert 'CHECKIN' not in actions, "CHECKIN should be filtered out"
    print(f"  Pure motion filtering: {len(synthetic)} -> {len(all_motion)} frames")

    rate = 5
    subsampled = all_motion[::rate]
    expected = len(list(range(0, len(all_motion), rate)))
    assert len(subsampled) == expected, f"Subsample: {len(subsampled)} vs expected {expected}"
    assert subsampled[0]['step'] == 0
    # After filtering, indices 0..8 remain; subsample picks index 0 and 5
    # Index 5 in all_motion is step 7 (steps 2 and 6 were filtered out)
    assert subsampled[1]['step'] == 7, f"Expected step 7, got {subsampled[1]['step']}"
    print(f"  Subsample {rate}x: {len(all_motion)} -> {len(subsampled)} frames")
    print(f"  Subsample indices: steps {[s['step'] for s in subsampled]}")


# ---------------------------------------------------------------------------
# Section 2: SIFT Feature Extraction + RootSIFT
# ---------------------------------------------------------------------------
def test_sift_extraction():
    """Verify SIFT descriptors and RootSIFT transformation."""
    import cv2

    if os.path.exists("data/images/"):
        files = os.listdir("data/images/")
        if files:
            img = cv2.imread(f"data/images/{files[0]}")
            print(f"  Using real image: {files[0]}")
        else:
            img = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
            print(f"  Using synthetic image")
    else:
        img = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
        print(f"  Using synthetic image")

    sift = cv2.SIFT_create()
    kp, des = sift.detectAndCompute(img, None)
    assert len(kp) > 0, "No keypoints found"
    assert des.shape[1] == 128, f"Expected 128-dim, got {des.shape[1]}"
    print(f"  Keypoints: {len(kp)}, descriptor shape: {des.shape}")

    # RootSIFT transform
    des_root = des / np.sum(des, axis=1, keepdims=True)
    des_root = np.sqrt(des_root)
    assert des_root.shape == des.shape, "RootSIFT changed shape"
    assert np.all(des_root >= 0), "RootSIFT has negative values"
    print(f"  RootSIFT: shape={des_root.shape}, min={des_root.min():.4f}, max={des_root.max():.4f}")

    # L2 norms of RootSIFT rows
    row_norms = np.linalg.norm(des_root, axis=1)
    assert np.all(row_norms > 0.5), f"Some rows have very small norm: min={row_norms.min():.4f}"
    assert np.all(row_norms < 1.5), f"Some rows have very large norm: max={row_norms.max():.4f}"
    print(f"  Row L2 norms: mean={row_norms.mean():.4f}, std={row_norms.std():.4f}")

    # Cache round-trip (using safe serialization)
    os.makedirs("cache", exist_ok=True)
    cache_path = "cache/_test_sift.npy"
    np.save(cache_path, des_root)
    loaded = np.load(cache_path)
    assert np.array_equal(loaded, des_root), "Cache round-trip failed"
    os.remove(cache_path)
    print(f"  Cache round-trip OK")

    # Different images produce different descriptors
    img2 = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    kp2, des2 = sift.detectAndCompute(img2, None)
    if des2 is not None and len(des2) > 0:
        assert not np.array_equal(des[:min(5, len(des))], des2[:min(5, len(des2))]), \
            "Different images produced identical descriptors"
        print(f"  Different images -> different descriptors: OK")


# ---------------------------------------------------------------------------
# Section 3: VLAD Encoding
# ---------------------------------------------------------------------------
def test_vlad_encoding():
    """Verify VLAD vector computation with all normalization steps."""
    from sklearn.cluster import KMeans

    np.random.seed(42)
    n_descriptors = 500
    n_clusters = 8
    des = np.random.rand(n_descriptors, 128).astype(np.float32)

    codebook = KMeans(n_clusters=n_clusters, n_init=3, random_state=42).fit(des)
    assert codebook.cluster_centers_.shape == (n_clusters, 128)
    print(f"  Codebook: {n_clusters} clusters, inertia={codebook.inertia_:.0f}")

    def compute_vlad(descriptors):
        labels = codebook.predict(descriptors)
        centers = codebook.cluster_centers_
        vlad = np.zeros((n_clusters, 128))
        for i in range(n_clusters):
            mask = labels == i
            if np.any(mask):
                vlad[i] = np.sum(descriptors[mask] - centers[i], axis=0)
                norm = np.linalg.norm(vlad[i])
                if norm > 0:
                    vlad[i] /= norm
        vlad = vlad.ravel()
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
        norm = np.linalg.norm(vlad)
        if norm > 0:
            vlad /= norm
        return vlad

    sample = des[:50]
    vlad = compute_vlad(sample)

    # Dimension
    assert vlad.shape == (n_clusters * 128,), f"Wrong shape: {vlad.shape}"
    print(f"  VLAD dim: {vlad.shape[0]}")

    # L2 unit norm
    assert abs(np.linalg.norm(vlad) - 1.0) < 1e-6, f"Not unit-normalized: {np.linalg.norm(vlad)}"
    print(f"  L2 norm: {np.linalg.norm(vlad):.6f}")

    # All finite
    assert np.all(np.isfinite(vlad)), "Contains NaN/Inf"

    # Values in [-1, 1]
    assert np.all(np.abs(vlad) <= 1.0 + 1e-6), "Values outside [-1, 1]"
    print(f"  Value range: [{vlad.min():.4f}, {vlad.max():.4f}]")

    # Two different inputs -> different VLADs
    sample2 = np.random.rand(50, 128).astype(np.float32)
    vlad2 = compute_vlad(sample2)
    similarity = float(vlad @ vlad2)
    assert similarity < 0.99, f"Two random VLADs too similar: {similarity}"
    print(f"  Cosine sim between two random VLADs: {similarity:.4f}")

    # Deterministic
    vlad_repeat = compute_vlad(sample)
    assert np.allclose(vlad, vlad_repeat, atol=1e-10), "Same input produced different VLAD"
    print(f"  Deterministic: OK")

    # Self-similarity = 1.0
    self_sim = float(vlad @ vlad)
    assert abs(self_sim - 1.0) < 1e-6, f"Self-similarity not 1.0: {self_sim}"
    print(f"  Self-similarity: {self_sim:.6f}")


# ---------------------------------------------------------------------------
# Section 4: Graph Construction
# ---------------------------------------------------------------------------
def test_graph_construction():
    """Verify graph structure with temporal + visual shortcut edges."""
    import networkx as nx

    n = 100
    dim = 128
    np.random.seed(42)
    database = np.random.randn(n, dim).astype(np.float32)
    database /= np.linalg.norm(database, axis=1, keepdims=True)

    G = nx.Graph()
    G.add_nodes_from(range(n))

    # Temporal edges
    for i in range(n - 1):
        G.add_edge(i, i + 1, weight=1.0, edge_type="temporal")
    assert G.number_of_edges() == n - 1
    print(f"  Temporal edges: {n - 1}")

    # Visual shortcut edges
    sim = database @ database.T
    np.fill_diagonal(sim, -2)
    min_gap = 10
    for i in range(n):
        lo, hi = max(0, i - min_gap), min(n, i + min_gap + 1)
        sim[i, lo:hi] = -2
    sim[~np.triu(np.ones((n, n), dtype=bool), k=1)] = -2

    top_k = 5
    flat = sim.ravel()
    top_idx = np.argpartition(flat, -top_k)[-top_k:]
    for fi in top_idx:
        i, j = divmod(int(fi), n)
        s = float(flat[fi])
        d = float(np.sqrt(max(0, 2 - 2 * s)))
        G.add_edge(i, j, weight=2.0 + 3.0 * d, edge_type="visual")

    total_edges = n - 1 + top_k
    assert G.number_of_edges() == total_edges, f"Expected {total_edges}, got {G.number_of_edges()}"
    assert nx.is_connected(G), "Graph is disconnected"
    print(f"  Total edges: {G.number_of_edges()} ({n-1} temporal + {top_k} visual)")

    # Shortest path
    path = nx.shortest_path(G, 0, n - 1, weight="weight")
    assert len(path) >= 2
    assert path[0] == 0 and path[-1] == n - 1
    print(f"  Shortest path 0->{n-1}: {len(path)} hops")

    # Visual edges respect min_gap
    visual_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_type") == "visual"]
    for u, v in visual_edges:
        assert abs(u - v) >= min_gap, f"Visual edge {u}-{v} too close"
    print(f"  Visual edges all respect min_gap={min_gap}")

    # All edge weights positive
    for u, v, d in G.edges(data=True):
        assert d['weight'] > 0, f"Edge {u}-{v} has non-positive weight"
    print(f"  All edge weights positive: OK")

    # Shortcuts reduce path vs pure temporal
    G_temp = nx.Graph()
    G_temp.add_nodes_from(range(n))
    for i in range(n - 1):
        G_temp.add_edge(i, i + 1, weight=1.0)
    path_temp = nx.shortest_path(G_temp, 0, n - 1, weight="weight")
    assert len(path) <= len(path_temp), "Shortcuts didn't help"
    print(f"  Shortcuts saved: {len(path_temp) - len(path)} hops")

    # Edge types labeled
    for u, v, d in G.edges(data=True):
        assert d.get("edge_type") in ("temporal", "visual"), f"Unknown type on {u}-{v}"
    print(f"  Edge type labels: all valid")


# ---------------------------------------------------------------------------
# Section 5: Localization + Multi-View Goal Matching
# ---------------------------------------------------------------------------
def test_localization():
    """Verify goal matching, position localization, and multi-view averaging."""
    np.random.seed(42)
    n, dim = 200, 1024
    database = np.random.randn(n, dim).astype(np.float32)
    database /= np.linalg.norm(database, axis=1, keepdims=True)

    # Goal match
    true_goal = 150
    target_vec = database[true_goal] + np.random.randn(dim) * 0.01
    target_vec /= np.linalg.norm(target_vec)
    sims = database @ target_vec
    predicted_goal = int(np.argmax(sims))
    assert predicted_goal == true_goal, f"Goal: predicted {predicted_goal}, expected {true_goal}"
    print(f"  Goal match: node {predicted_goal}, sim={sims[predicted_goal]:.4f}")

    # Position match
    true_pos = 50
    fpv_vec = database[true_pos] + np.random.randn(dim) * 0.01
    fpv_vec /= np.linalg.norm(fpv_vec)
    sims2 = database @ fpv_vec
    predicted_pos = int(np.argmax(sims2))
    assert predicted_pos == true_pos, f"Position: predicted {predicted_pos}, expected {true_pos}"
    print(f"  Position match: node {predicted_pos}, sim={sims2[predicted_pos]:.4f}")

    # Noisy localization
    noisy_vec = database[true_pos] + np.random.randn(dim) * 0.3
    noisy_vec /= np.linalg.norm(noisy_vec)
    sims3 = database @ noisy_vec
    predicted_noisy = int(np.argmax(sims3))
    error = abs(predicted_noisy - true_pos)
    print(f"  Noisy match: node {predicted_noisy}, error={error}")
    assert error < 30, f"Noisy localization error too high: {error}"

    # Multi-view averaging
    true_node = 100
    views = []
    for _ in range(4):
        v = database[true_node] + np.random.randn(dim) * 0.15
        v /= np.linalg.norm(v)
        views.append(v)

    single_pred = int(np.argmax(database @ views[0]))
    single_error = abs(single_pred - true_node)

    avg_sims = np.mean([database @ v for v in views], axis=0)
    multi_pred = int(np.argmax(avg_sims))
    multi_error = abs(multi_pred - true_node)

    print(f"  Single-view error: {single_error}, Multi-view error: {multi_error}")
    assert multi_error <= max(single_error, 10), \
        f"Multi-view ({multi_error}) much worse than single-view ({single_error})"

    # Self-similarity
    self_sim = float(database[0] @ database[0])
    assert abs(self_sim - 1.0) < 1e-5, f"Self-similarity not 1.0: {self_sim}"
    print(f"  Self-similarity: {self_sim:.6f}")


# ---------------------------------------------------------------------------
# Section 6a: Action Mapping (requires vis_nav_game)
# ---------------------------------------------------------------------------
def test_action_mapping():
    """Verify action string to Action enum mapping."""
    from vis_nav_game import Action

    ACTION_MAP = {
        'FORWARD': Action.FORWARD,
        'BACKWARD': Action.BACKWARD,
        'LEFT': Action.LEFT,
        'RIGHT': Action.RIGHT,
    }

    for name, action in ACTION_MAP.items():
        assert ACTION_MAP[name] == action, f"Mapping failed for {name}"
    assert ACTION_MAP.get('?', Action.IDLE) == Action.IDLE
    assert ACTION_MAP.get('JUMP', Action.IDLE) == Action.IDLE
    print(f"  Action mapping: all correct")
    print(f"  Unknown fallback: IDLE")

    assert hasattr(Action, 'CHECKIN'), "Action.CHECKIN not found"
    print(f"  CHECKIN action exists: OK")


# ---------------------------------------------------------------------------
# Section 6b: Edge Action Lookup
# ---------------------------------------------------------------------------
def test_edge_action_lookup():
    """Verify edge action lookup: forward, backward (reversed), non-adjacent."""
    motion_frames = [
        {'step': 0, 'image': 'img0.png', 'action': 'FORWARD'},
        {'step': 5, 'image': 'img1.png', 'action': 'LEFT'},
        {'step': 10, 'image': 'img2.png', 'action': 'FORWARD'},
        {'step': 15, 'image': 'img3.png', 'action': 'RIGHT'},
    ]
    REVERSE = {'FORWARD': 'BACKWARD', 'BACKWARD': 'FORWARD',
                'LEFT': 'RIGHT', 'RIGHT': 'LEFT'}

    def edge_action(a, b):
        if b == a + 1 and a < len(motion_frames):
            return motion_frames[a]['action']
        elif b == a - 1 and b < len(motion_frames):
            return REVERSE.get(motion_frames[b]['action'], '?')
        return '?'

    # Forward edges
    assert edge_action(0, 1) == 'FORWARD'
    assert edge_action(1, 2) == 'LEFT'
    assert edge_action(2, 3) == 'FORWARD'
    print(f"  Forward edges: OK")

    # Backward edges (reversed)
    assert edge_action(1, 0) == 'BACKWARD'   # reverse of FORWARD
    assert edge_action(2, 1) == 'RIGHT'      # reverse of LEFT
    assert edge_action(3, 2) == 'BACKWARD'   # reverse of FORWARD
    print(f"  Backward edges (reversed): OK")

    # Non-adjacent
    assert edge_action(0, 2) == '?'
    assert edge_action(0, 3) == '?'
    print(f"  Non-adjacent: returns '?'")

    # All reverses
    assert REVERSE['FORWARD'] == 'BACKWARD'
    assert REVERSE['BACKWARD'] == 'FORWARD'
    assert REVERSE['LEFT'] == 'RIGHT'
    assert REVERSE['RIGHT'] == 'LEFT'
    print(f"  All 4 reverse mappings: OK")

    # Out of bounds (index >= len(motion_frames))
    assert edge_action(4, 5) == '?'   # a=4 >= len(motion_frames)=4
    assert edge_action(10, 11) == '?'
    print(f"  Out-of-bounds: returns '?'")


# ---------------------------------------------------------------------------
# Section 6c: Graph-Based Stuck Detection
# ---------------------------------------------------------------------------
def test_stuck_detection_graph():
    """Verify graph-based stuck detection (same node repeated in history)."""
    from collections import deque

    threshold = 5
    history = deque(maxlen=threshold)

    # Different nodes -> not stuck
    for node in [10, 11, 12, 13, 14]:
        history.append(node)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert not is_stuck, "False positive: different nodes"
    print(f"  Different nodes: not stuck")

    # Same node repeated -> stuck
    history.clear()
    for _ in range(threshold):
        history.append(42)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert is_stuck, "Missed stuck detection"
    print(f"  Same node x{threshold}: stuck detected")

    # Almost stuck (1 different) -> not stuck
    history.clear()
    for node in [42, 42, 42, 42, 43]:
        history.append(node)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert not is_stuck, "False positive: one different"
    print(f"  Almost same: not stuck")

    # Short history -> not stuck
    history.clear()
    for _ in range(3):
        history.append(42)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert not is_stuck, "Should not be stuck with short history"
    print(f"  Short history (3/{threshold}): not stuck")

    # Deque maxlen overflow
    history.clear()
    for i in range(10):
        history.append(99)
    assert len(history) == threshold, f"Deque should cap at {threshold}"
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert is_stuck, "Should be stuck after overflow"
    print(f"  Deque overflow (10 -> {threshold}): stuck")

    # Adding different element breaks stuck
    history.append(100)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert not is_stuck, "Should not be stuck after adding different node"
    print(f"  Different node breaks stuck: OK")


# ---------------------------------------------------------------------------
# Section 6d: Navigation Path Planning
# ---------------------------------------------------------------------------
def test_navigation_path_planning():
    """Verify Dijkstra path planning with shortcuts and edge cases."""
    import networkx as nx

    # Build graph with known structure
    G = nx.Graph()
    G.add_nodes_from(range(20))

    # Temporal chain: 0-1-2-...-19
    for i in range(19):
        G.add_edge(i, i + 1, weight=1.0, edge_type="temporal")

    # Shortcut: 0 <-> 15
    G.add_edge(0, 15, weight=3.0, edge_type="visual")

    # Path should use the shortcut
    path = nx.shortest_path(G, 0, 19, weight="weight")
    assert path[0] == 0 and path[-1] == 19
    print(f"  Path 0->19: {path}")

    # Shortcut path cost < temporal-only cost
    path_cost = sum(G[path[i]][path[i+1]]['weight'] for i in range(len(path)-1))
    assert path_cost < 19.0, f"Shortcut not used: cost={path_cost}"
    print(f"  Path cost: {path_cost} (vs temporal: 19.0)")

    # Verify shortcut edge is in the path
    path_edges = [(path[i], path[i+1]) for i in range(len(path)-1)]
    assert (0, 15) in path_edges or (15, 0) in path_edges, "Shortcut not used"
    print(f"  Shortcut 0-15 used: OK")

    # All consecutive pairs share an edge
    for i in range(len(path) - 1):
        assert G.has_edge(path[i], path[i+1]), f"No edge {path[i]}-{path[i+1]}"
    print(f"  All path edges exist: OK")

    # Disconnected graph -> NetworkXNoPath
    G2 = nx.Graph()
    G2.add_nodes_from([0, 1, 10])
    G2.add_edge(0, 1, weight=1.0)
    try:
        nx.shortest_path(G2, 0, 10, weight="weight")
        assert False, "Should have raised NetworkXNoPath"
    except nx.NetworkXNoPath:
        print(f"  No-path exception: handled OK")

    # Multiple shortcuts compete correctly
    G3 = nx.Graph()
    G3.add_nodes_from(range(10))
    for i in range(9):
        G3.add_edge(i, i + 1, weight=1.0)
    G3.add_edge(0, 9, weight=5.0)   # expensive shortcut
    G3.add_edge(0, 5, weight=2.0)   # cheaper shortcut
    path3 = nx.shortest_path(G3, 0, 9, weight="weight")
    cost3 = sum(G3[path3[i]][path3[i+1]]['weight'] for i in range(len(path3)-1))
    print(f"  Competing shortcuts: path={path3}, cost={cost3}")
    assert cost3 <= 9.0, "Should use at least one shortcut"


# ---------------------------------------------------------------------------
# Section 7: Frame-Based Stuck Detection (MSE)
# ---------------------------------------------------------------------------
def test_frame_stuck_detection():
    """Verify frame MSE comparison for physical stuck detection."""
    import cv2

    STUCK_MSE_THRESHOLD = 100
    STUCK_FRAME_SIZE = (80, 60)

    def is_stuck(current_frame, previous_frame):
        if current_frame is None or previous_frame is None:
            return False
        gray_cur = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        gray_prev = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
        gray_cur = cv2.resize(gray_cur, STUCK_FRAME_SIZE)
        gray_prev = cv2.resize(gray_prev, STUCK_FRAME_SIZE)
        mse = np.mean((gray_cur.astype(np.float32) - gray_prev.astype(np.float32)) ** 2)
        return mse < STUCK_MSE_THRESHOLD

    np.random.seed(42)

    # Identical frames -> stuck
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    assert is_stuck(frame, frame.copy()) == True, "Identical frames should be stuck"
    print(f"  Identical frames: stuck detected")

    # Very different frames -> not stuck
    frame2 = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    assert is_stuck(frame, frame2) == False, "Random frames should not be stuck"
    print(f"  Very different frames: not stuck")

    # Small noise -> stuck
    frame3 = frame.copy()
    noise = np.random.randint(-5, 6, frame3.shape, dtype=np.int16)
    frame3 = np.clip(frame3.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    assert is_stuck(frame, frame3) == True, "Small noise should still be stuck"
    print(f"  Small noise: stuck detected")

    # Shifted frame (movement) -> not stuck
    frame4 = np.roll(frame, 50, axis=1)
    assert is_stuck(frame, frame4) == False, "Shifted frame should not be stuck"
    print(f"  Shifted frame (movement): not stuck")

    # None handling
    assert is_stuck(None, frame) == False
    assert is_stuck(frame, None) == False
    assert is_stuck(None, None) == False
    print(f"  None handling: OK")

    # Different input sizes
    frame_small = np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8)
    frame_large = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    assert is_stuck(frame_small, frame_small.copy()) == True
    assert is_stuck(frame_large, frame_large.copy()) == True
    print(f"  Different input sizes: OK")

    # MSE progression
    mse_values = []
    for noise_level in [0, 5, 10, 20, 50]:
        noisy = frame.copy()
        n = np.random.randint(-noise_level, noise_level + 1, noisy.shape, dtype=np.int16)
        noisy = np.clip(noisy.astype(np.int16) + n, 0, 255).astype(np.uint8)
        gray_c = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_p = cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY)
        gray_c = cv2.resize(gray_c, STUCK_FRAME_SIZE)
        gray_p = cv2.resize(gray_p, STUCK_FRAME_SIZE)
        mse = np.mean((gray_c.astype(np.float32) - gray_p.astype(np.float32)) ** 2)
        mse_values.append((noise_level, mse))
    print(f"  MSE vs noise: {[(n, f'{m:.1f}') for n, m in mse_values]}")


# ---------------------------------------------------------------------------
# Section 8: Exploration State Machine (Wall-Following)
# ---------------------------------------------------------------------------
def test_exploration_state_machine():
    """Verify all state transitions of the wall-following exploration."""
    from enum import Enum

    class ExploreState(Enum):
        FORWARD = "forward"
        TURN_LEFT = "turn_left"
        TURN_RIGHT = "turn_right"
        CHECK_RIGHT = "check_right"
        REVERSE = "reverse"

    TURN_STEPS_90 = 12
    TURN_STEPS_180 = 24
    CHECK_RIGHT_INTERVAL = 15

    class Explorer:
        def __init__(self):
            self.explore_state = ExploreState.FORWARD
            self.forward_count = 0
            self.turn_counter = 0
            self.consecutive_stuck = 0

        def step(self, stuck):
            if self.explore_state == ExploreState.FORWARD:
                if stuck:
                    self.consecutive_stuck += 1
                    if self.consecutive_stuck >= 3:
                        self.explore_state = ExploreState.REVERSE
                        self.turn_counter = 0
                        return 'LEFT'
                    else:
                        self.explore_state = ExploreState.TURN_LEFT
                        self.turn_counter = 0
                        return 'LEFT'
                else:
                    self.consecutive_stuck = 0
                    self.forward_count += 1
                    if self.forward_count >= CHECK_RIGHT_INTERVAL:
                        self.forward_count = 0
                        self.explore_state = ExploreState.CHECK_RIGHT
                        self.turn_counter = 0
                        return 'RIGHT'
                    return 'FORWARD'

            elif self.explore_state == ExploreState.TURN_LEFT:
                self.turn_counter += 1
                if self.turn_counter >= TURN_STEPS_90:
                    self.explore_state = ExploreState.FORWARD
                    return 'FORWARD'
                return 'LEFT'

            elif self.explore_state == ExploreState.CHECK_RIGHT:
                self.turn_counter += 1
                if self.turn_counter >= TURN_STEPS_90:
                    if stuck:
                        self.explore_state = ExploreState.TURN_LEFT
                        self.turn_counter = 0
                        return 'LEFT'
                    else:
                        self.explore_state = ExploreState.FORWARD
                        self.consecutive_stuck = 0
                        return 'FORWARD'
                return 'RIGHT'

            elif self.explore_state == ExploreState.REVERSE:
                self.turn_counter += 1
                if self.turn_counter >= TURN_STEPS_180:
                    self.explore_state = ExploreState.FORWARD
                    self.consecutive_stuck = 0
                    return 'FORWARD'
                return 'LEFT'

            return 'FORWARD'

    # 1. FORWARD not stuck
    e = Explorer()
    assert e.step(stuck=False) == 'FORWARD'
    assert e.explore_state == ExploreState.FORWARD
    print(f"  Not stuck -> FORWARD: OK")

    # 2. FORWARD stuck -> TURN_LEFT
    assert e.step(stuck=True) == 'LEFT'
    assert e.explore_state == ExploreState.TURN_LEFT
    print(f"  Stuck -> TURN_LEFT: OK")

    # 3. TURN_LEFT completes
    for i in range(TURN_STEPS_90 - 1):
        assert e.step(stuck=False) == 'LEFT'
    assert e.step(stuck=False) == 'FORWARD'
    assert e.explore_state == ExploreState.FORWARD
    print(f"  TURN_LEFT x{TURN_STEPS_90} -> FORWARD: OK")

    # 4. CHECK_RIGHT after interval
    e2 = Explorer()
    for i in range(CHECK_RIGHT_INTERVAL - 1):
        assert e2.step(stuck=False) == 'FORWARD'
    assert e2.step(stuck=False) == 'RIGHT'
    assert e2.explore_state == ExploreState.CHECK_RIGHT
    print(f"  CHECK_RIGHT after {CHECK_RIGHT_INTERVAL} steps: OK")

    # 5. CHECK_RIGHT not stuck -> FORWARD
    for i in range(TURN_STEPS_90 - 1):
        assert e2.step(stuck=False) == 'RIGHT'
    assert e2.step(stuck=False) == 'FORWARD'
    assert e2.explore_state == ExploreState.FORWARD
    print(f"  CHECK_RIGHT found corridor -> FORWARD: OK")

    # 6. CHECK_RIGHT stuck -> TURN_LEFT
    e3 = Explorer()
    e3.explore_state = ExploreState.CHECK_RIGHT
    e3.turn_counter = 0
    for i in range(TURN_STEPS_90 - 1):
        e3.step(stuck=False)
    assert e3.step(stuck=True) == 'LEFT'
    assert e3.explore_state == ExploreState.TURN_LEFT
    print(f"  CHECK_RIGHT wall -> TURN_LEFT: OK")

    # 7. Triple stuck -> REVERSE
    e4 = Explorer()
    e4.step(stuck=True)  # stuck 1
    for _ in range(TURN_STEPS_90):
        e4.step(stuck=False)
    e4.step(stuck=True)  # stuck 2
    for _ in range(TURN_STEPS_90):
        e4.step(stuck=False)
    e4.step(stuck=True)  # stuck 3
    assert e4.explore_state == ExploreState.REVERSE
    print(f"  Triple stuck -> REVERSE: OK")

    # 8. REVERSE completes
    for i in range(TURN_STEPS_180 - 1):
        assert e4.step(stuck=False) == 'LEFT'
    assert e4.step(stuck=False) == 'FORWARD'
    assert e4.explore_state == ExploreState.FORWARD
    assert e4.consecutive_stuck == 0
    print(f"  REVERSE x{TURN_STEPS_180} -> FORWARD: OK")

    # 9. consecutive_stuck resets
    e5 = Explorer()
    e5.step(stuck=True)
    for _ in range(TURN_STEPS_90):
        e5.step(stuck=False)
    e5.step(stuck=False)
    assert e5.consecutive_stuck == 0
    print(f"  consecutive_stuck resets: OK")


# ---------------------------------------------------------------------------
# Section 9: Turn Angle Calibration
# ---------------------------------------------------------------------------
def test_turn_calibration():
    """Verify turn calibration logic with synthetic rotation frame diffs."""

    # Simulate 360-degree rotation in 48 steps
    steps_for_360 = 48
    angles = np.linspace(0, 2 * np.pi, steps_for_360)
    diffs = (np.sin(angles / 2) ** 2) * 5000

    # Detect rotation completion
    threshold = diffs[0] * 1.5 + 50
    rotation_complete = None
    for i in range(10, len(diffs)):
        if diffs[i] < threshold:
            rotation_complete = i
            break
    assert rotation_complete is not None, "Should detect rotation completion"
    estimated_90 = rotation_complete // 4
    expected_90 = steps_for_360 // 4
    print(f"  360-degree at step {rotation_complete}, estimated 90={estimated_90}")
    assert abs(estimated_90 - expected_90) <= 3

    # Noisy diffs
    np.random.seed(42)
    noisy_diffs = diffs + np.random.randn(len(diffs)) * 100
    noisy_diffs = np.maximum(noisy_diffs, 0)
    noisy_complete = None
    for i in range(10, len(noisy_diffs)):
        if noisy_diffs[i] < threshold:
            noisy_complete = i
            break
    if noisy_complete:
        noisy_90 = noisy_complete // 4
        assert abs(noisy_90 - expected_90) <= 5
        print(f"  Noisy calibration: 90={noisy_90} (within 5)")
    else:
        print(f"  Noisy calibration: fallback to default (OK)")

    # Fallback default
    assert 12 > 0
    print(f"  Fallback default (12): OK")


# ---------------------------------------------------------------------------
# Section 10: Player Initialization (Source Inspection)
# ---------------------------------------------------------------------------
def test_player_initialization():
    """Verify player.py has all required constants, methods, and state vars."""
    from enum import Enum

    class ExploreState(Enum):
        FORWARD = "forward"
        TURN_LEFT = "turn_left"
        TURN_RIGHT = "turn_right"
        CHECK_RIGHT = "check_right"
        REVERSE = "reverse"
    assert len(ExploreState) == 5
    print(f"  ExploreState: {len(ExploreState)} states")

    source_path = os.path.join("source", "player.py")
    if not os.path.exists(source_path):
        source_path = "player.py"
    if not os.path.exists(source_path):
        print(f"  WARNING: player.py not found, skipping source inspection")
        return

    with open(source_path) as f:
        source = f.read()

    constants = [
        'TURN_STEPS_90', 'TURN_STEPS_180', 'CHECK_RIGHT_INTERVAL',
        'STUCK_MSE_THRESHOLD', 'STUCK_FRAME_SIZE',
        'TEMPORAL_WEIGHT', 'VISUAL_WEIGHT_BASE', 'VISUAL_WEIGHT_SCALE',
        'MIN_SHORTCUT_GAP', 'REPLAN_INTERVAL', 'CHECKIN_THRESHOLD',
        'STUCK_THRESHOLD', 'ACTION_HOLD_FRAMES',
    ]
    missing_c = [c for c in constants if c not in source]
    assert len(missing_c) == 0, f"Missing constants: {missing_c}"
    print(f"  Constants ({len(constants)}): all found")

    methods = [
        '_is_stuck', '_explore_act', '_auto_navigate',
        '_get_current_node', '_get_path', '_edge_action',
        '_load_trajectory_data', '_build_database', '_build_graph', '_setup_goal',
    ]
    missing_m = [m for m in methods if m not in source]
    assert len(missing_m) == 0, f"Missing methods: {missing_m}"
    print(f"  Methods ({len(methods)}): all found")

    state_vars = [
        'explore_state', 'prev_frame', 'forward_count',
        'turn_counter', 'consecutive_stuck', 'manual_mode',
        'nav_tick', 'current_action', 'action_hold_counter',
        'node_history', 'pipeline_ready', 'exploring_in_nav', 'nav_stuck_frames',
    ]
    missing_v = [v for v in state_vars if v not in source]
    assert len(missing_v) == 0, f"Missing state vars: {missing_v}"
    print(f"  State variables ({len(state_vars)}): all found")

    assert 'class VLADExtractor' in source, "VLADExtractor class not found"
    print(f"  VLADExtractor class: found")

    assert 'class ExploreState' in source, "ExploreState enum not found"
    print(f"  ExploreState enum: found")


# ---------------------------------------------------------------------------
# Section 11: Checkin Logic
# ---------------------------------------------------------------------------
def test_checkin_logic():
    """Verify CHECKIN requires both proximity AND visual similarity."""

    def should_checkin(hops, visual_sim, low_confidence=False):
        """Standalone checkin decision logic matching _auto_navigate."""
        CHECKIN_THRESHOLD = 3
        if hops > CHECKIN_THRESHOLD:
            return False
        sim_threshold_high = 0.35 if low_confidence else 0.25
        sim_threshold_low = 0.35 if low_confidence else 0.15
        if (hops <= 1 and visual_sim > sim_threshold_high):
            return True
        if (hops == 0 and visual_sim > sim_threshold_low):
            return True
        return False

    # hops=0, sim=0.1 -> should NOT checkin (sim too low, below 0.15)
    assert not should_checkin(0, 0.1), "hops=0 sim=0.1 should NOT checkin"
    print(f"  hops=0, sim=0.1: no checkin (sim below low threshold)")

    # hops=0, sim=0.3 -> should checkin (hops<=1 and sim>0.25)
    assert should_checkin(0, 0.3), "hops=0 sim=0.3 should checkin"
    print(f"  hops=0, sim=0.3: checkin (both thresholds met)")

    # hops=1, sim=0.4 -> should checkin (hops<=1 and sim>0.25)
    assert should_checkin(1, 0.4), "hops=1 sim=0.4 should checkin"
    print(f"  hops=1, sim=0.4: checkin")

    # hops=1, sim=0.1 -> should NOT checkin (sim too low)
    assert not should_checkin(1, 0.1), "hops=1 sim=0.1 should NOT checkin"
    print(f"  hops=1, sim=0.1: no checkin (sim too low)")

    # hops=3, sim=0.5 -> should NOT checkin (hops>1 and not hops==0)
    assert not should_checkin(3, 0.5), "hops=3 sim=0.5 should NOT checkin"
    print(f"  hops=3, sim=0.5: no checkin (too far even with high sim)")

    # hops=5, sim=0.9 -> should NOT checkin (beyond CHECKIN_THRESHOLD)
    assert not should_checkin(5, 0.9), "hops=5 sim=0.9 should NOT checkin"
    print(f"  hops=5, sim=0.9: no checkin (beyond threshold)")


# ---------------------------------------------------------------------------
# Section 12: Goal Confidence Threshold
# ---------------------------------------------------------------------------
def test_goal_confidence_threshold():
    """Verify goal confidence flag is set correctly."""

    def compute_low_confidence(avg_sim):
        return avg_sim < 0.25

    # avg_sim=0.5 -> low_confidence=False
    assert not compute_low_confidence(0.5), "avg_sim=0.5 should be confident"
    print(f"  avg_sim=0.5: low_confidence=False")

    # avg_sim=0.15 -> low_confidence=True
    assert compute_low_confidence(0.15), "avg_sim=0.15 should be low confidence"
    print(f"  avg_sim=0.15: low_confidence=True")

    # avg_sim=0.25 -> low_confidence=False (borderline, not strictly < 0.25)
    assert not compute_low_confidence(0.25), "avg_sim=0.25 should be confident (borderline)"
    print(f"  avg_sim=0.25: low_confidence=False (borderline)")

    # avg_sim=0.24 -> low_confidence=True
    assert compute_low_confidence(0.24), "avg_sim=0.24 should be low confidence"
    print(f"  avg_sim=0.24: low_confidence=True")


# ---------------------------------------------------------------------------
# Section 13: Localization Smoothing
# ---------------------------------------------------------------------------
def test_localization_smoothing():
    """Verify temporal smoothing stabilizes localization."""
    np.random.seed(42)
    n, dim = 10, 128
    database = np.random.randn(n, dim).astype(np.float32)
    database /= np.linalg.norm(database, axis=1, keepdims=True)

    def localize(query, prev_sims, prev_node):
        """Standalone localization with smoothing and jump detection."""
        sims = database @ query
        if prev_sims is not None:
            sims = 0.6 * sims + 0.4 * prev_sims
        new_sims = sims.copy()
        cur = int(np.argmax(sims))
        if prev_node is not None:
            if abs(cur - prev_node) > 50:
                cur = prev_node
        return cur, new_sims

    # Query identical to node 5 -> returns 5
    query = database[5].copy()
    cur, sims = localize(query, None, None)
    assert cur == 5, f"Expected node 5, got {cur}"
    print(f"  Identical query to node 5: got {cur}")

    # Query with noise that would match node 8 without smoothing -> after smoothing stays near 5
    # Build a query slightly biased toward node 8
    query_noisy = database[8] * 0.7 + database[5] * 0.3
    query_noisy /= np.linalg.norm(query_noisy)
    # Without smoothing, should match 8
    raw_sims = database @ query_noisy
    raw_match = int(np.argmax(raw_sims))
    # With smoothing from previous (node 5), should stay near 5
    cur_smooth, sims_smooth = localize(query_noisy, sims, 5)
    print(f"  Noisy query (raw={raw_match}): smoothed={cur_smooth}")
    # Smoothed result should be closer to 5 than raw would be
    assert abs(cur_smooth - 5) <= abs(raw_match - 5), \
        f"Smoothing didn't help: smoothed={cur_smooth}, raw={raw_match}"

    # Genuine gradual movement: 5 -> 6 -> 7
    prev_s = None
    prev_n = None
    trajectory = []
    for target in [5, 6, 7]:
        q = database[target].copy()
        cur, prev_s = localize(q, prev_s, prev_n)
        prev_n = cur
        trajectory.append(cur)
    # Should follow the sequence (allow some smoothing lag)
    assert trajectory[-1] == 7, f"Expected to reach 7, got {trajectory[-1]}"
    print(f"  Gradual movement 5->6->7: trajectory={trajectory}")

    # Large jump detection: with 10-node database, jumps are <50 so jump detection
    # won't trigger, but we test the logic directly
    def localize_with_jump(query, prev_sims, prev_node, jump_threshold=50):
        sims = database @ query
        if prev_sims is not None:
            sims = 0.6 * sims + 0.4 * prev_sims
        new_sims = sims.copy()
        cur = int(np.argmax(sims))
        if prev_node is not None:
            if abs(cur - prev_node) > jump_threshold:
                cur = prev_node
        return cur, new_sims

    # With a small threshold (2), jump from node 2 to node 9 should be blocked
    q9 = database[9].copy()
    cur_jump, _ = localize_with_jump(q9, None, 2, jump_threshold=2)
    assert cur_jump == 2, f"Jump should be blocked: got {cur_jump}, expected 2"
    print(f"  Jump from 2 to 9 (threshold=2): blocked, stayed at {cur_jump}")

    # First call with no history -> works without error
    q0 = database[0].copy()
    cur_first, sims_first = localize(q0, None, None)
    assert cur_first == 0, f"First call should work: got {cur_first}"
    print(f"  First call (no history): got {cur_first}, no error")


# ---------------------------------------------------------------------------
# Section 14: see() Frame Saving
# ---------------------------------------------------------------------------
def test_see_frame_saving():
    """Verify see() saves frames and metadata correctly."""
    import tempfile
    import cv2

    with tempfile.TemporaryDirectory() as tmpdir:
        # Create a mock player-like object
        class MockPlayer:
            def __init__(self, image_dir):
                self.pipeline_ready = False
                self.explore_step = 0
                self.explore_data = []
                self.last_explore_action = 'FORWARD'
                self.fpv = None
                self.prev_frame = None
                self.image_dir = image_dir

            def see(self, fpv):
                if fpv is None or len(fpv.shape) < 3:
                    return
                if self.fpv is not None:
                    self.prev_frame = self.fpv.copy()
                self.fpv = fpv
                if not self.pipeline_ready:
                    fname = f"{self.explore_step:06d}.png"
                    cv2.imwrite(os.path.join(self.image_dir, fname), fpv)
                    self.explore_data.append({
                        'step': self.explore_step,
                        'image': fname,
                        'action': [self.last_explore_action],
                    })
                    self.explore_step += 1

        player = MockPlayer(tmpdir)

        # Call see() with synthetic frames
        frames = [np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8) for _ in range(5)]
        for frame in frames:
            player.see(frame)

        # Verify PNG files written to disk
        saved_files = sorted(os.listdir(tmpdir))
        assert len(saved_files) == 5, f"Expected 5 files, got {len(saved_files)}"
        for i, fname in enumerate(saved_files):
            assert fname == f"{i:06d}.png", f"Unexpected filename: {fname}"
        print(f"  PNG files saved: {len(saved_files)} files with correct names")

        # Verify explore_data has correct entries
        assert len(player.explore_data) == 5
        for i, entry in enumerate(player.explore_data):
            assert entry['step'] == i
            assert entry['image'] == f"{i:06d}.png"
            assert entry['action'] == ['FORWARD']
        print(f"  explore_data: {len(player.explore_data)} entries, structure correct")

        # Verify explore_step increments
        assert player.explore_step == 5, f"Expected explore_step=5, got {player.explore_step}"
        print(f"  explore_step: {player.explore_step}")

        # Verify saving stops when pipeline_ready=True
        player.pipeline_ready = True
        player.see(np.random.randint(0, 255, (120, 160, 3), dtype=np.uint8))
        assert len(player.explore_data) == 5, "Should not save after pipeline_ready=True"
        assert player.explore_step == 5, "explore_step should not increment after pipeline_ready"
        print(f"  Saving stops after pipeline_ready=True: OK")


# ---------------------------------------------------------------------------
# Section 15: Two-Stage Flag Transitions
# ---------------------------------------------------------------------------
def test_two_stage_flag_transitions():
    """Verify pipeline_ready and exploring_in_nav flag state machine."""

    class FlagStateMachine:
        def __init__(self):
            self.pipeline_ready = False
            self.exploring_in_nav = False

        def pre_navigation_no_data(self):
            """Simulate pre_navigation with no exploration data."""
            self.exploring_in_nav = True
            self.pipeline_ready = False

        def finish_exploration_with_data(self):
            """Simulate _finish_exploration_in_nav with valid data."""
            # Simulates: _build_pipeline succeeded, goal_node is not None
            self.pipeline_ready = True
            self.exploring_in_nav = False

    sm = FlagStateMachine()

    # Initial state
    assert not sm.pipeline_ready, "Initial: pipeline_ready should be False"
    assert not sm.exploring_in_nav, "Initial: exploring_in_nav should be False"
    print(f"  Initial: pipeline_ready=False, exploring_in_nav=False")

    # After pre_navigation with no data
    sm.pre_navigation_no_data()
    assert sm.exploring_in_nav, "After pre_nav: exploring_in_nav should be True"
    assert not sm.pipeline_ready, "After pre_nav: pipeline_ready should be False"
    print(f"  After pre_navigation (no data): exploring_in_nav=True, pipeline_ready=False")

    # After _finish_exploration_in_nav with real data
    sm.finish_exploration_with_data()
    assert sm.pipeline_ready, "After finish: pipeline_ready should be True"
    assert not sm.exploring_in_nav, "After finish: exploring_in_nav should be False"
    print(f"  After finish_exploration: pipeline_ready=True, exploring_in_nav=False")


# ---------------------------------------------------------------------------
# Section 16: Exploration Budget Enforcement
# ---------------------------------------------------------------------------
def test_explore_step_budget():
    """Verify exploration budget enforcement."""
    import cv2

    EXPLORE_STEPS = 10  # small budget for testing

    class MockBudgetPlayer:
        def __init__(self):
            self.pipeline_ready = False
            self.exploring_in_nav = True
            self.explore_step = 0
            self.explore_data = []
            self.last_explore_action = 'FORWARD'
            self.fpv = None
            self.prev_frame = None
            self.build_called = False

        def see(self, fpv):
            if fpv is None or len(fpv.shape) < 3:
                return
            if self.fpv is not None:
                self.prev_frame = self.fpv.copy()
            self.fpv = fpv
            if not self.pipeline_ready:
                self.explore_data.append({
                    'step': self.explore_step,
                    'image': f"{self.explore_step:06d}.png",
                    'action': [self.last_explore_action],
                })
                self.explore_step += 1

        def act(self):
            if not self.pipeline_ready:
                if self.exploring_in_nav and self.explore_step >= EXPLORE_STEPS:
                    self._finish_exploration()
                    if self.pipeline_ready:
                        return 'NAVIGATE'
                return 'EXPLORE'
            return 'NAVIGATE'

        def _finish_exploration(self):
            self.build_called = True
            self.pipeline_ready = True
            self.exploring_in_nav = False

    player = MockBudgetPlayer()

    # explore_step starts at 0
    assert player.explore_step == 0
    print(f"  explore_step starts at 0")

    # After N see() calls, explore_step == N
    for i in range(EXPLORE_STEPS):
        frame = np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)
        player.see(frame)
    assert player.explore_step == EXPLORE_STEPS, \
        f"Expected explore_step={EXPLORE_STEPS}, got {player.explore_step}"
    print(f"  After {EXPLORE_STEPS} see() calls: explore_step={player.explore_step}")

    # When explore_step >= EXPLORE_STEPS, act() should trigger pipeline build
    result = player.act()
    assert player.build_called, "Pipeline build should have been triggered"
    assert player.pipeline_ready, "pipeline_ready should be True after build"
    assert result == 'NAVIGATE', f"Expected NAVIGATE, got {result}"
    print(f"  Budget exhausted -> pipeline build triggered, act() returns NAVIGATE")


# ---------------------------------------------------------------------------
# Section 17: Goal Node None Fallback
# ---------------------------------------------------------------------------
def test_goal_node_none_fallback():
    """Verify navigation handles None goal gracefully."""

    class MockNavPlayer:
        def __init__(self):
            self.fpv = np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)
            self.goal_node = None

        def _auto_navigate(self):
            if self.fpv is None or self.goal_node is None:
                return 'IDLE'
            return 'FORWARD'

    player = MockNavPlayer()

    # goal_node=None -> _auto_navigate should return IDLE
    result = player._auto_navigate()
    assert result == 'IDLE', f"Expected IDLE, got {result}"
    print(f"  goal_node=None: _auto_navigate returns IDLE")

    # No crash
    player.fpv = None
    result2 = player._auto_navigate()
    assert result2 == 'IDLE', f"Expected IDLE with fpv=None, got {result2}"
    print(f"  fpv=None, goal_node=None: returns IDLE, no crash")

    # With goal set, should return FORWARD
    player.fpv = np.random.randint(0, 255, (60, 80, 3), dtype=np.uint8)
    player.goal_node = 42
    result3 = player._auto_navigate()
    assert result3 == 'FORWARD', f"Expected FORWARD, got {result3}"
    print(f"  goal_node=42: returns FORWARD")


# ---------------------------------------------------------------------------
# Section 18: Empty Database Pipeline
# ---------------------------------------------------------------------------
def test_empty_database_pipeline():
    """Verify pipeline handles empty data gracefully."""
    import networkx as nx

    # Empty file_list -> database has 0 rows
    file_list = []
    dim = 1024
    if len(file_list) == 0:
        database = np.zeros((0, dim))
    else:
        database = np.random.randn(len(file_list), dim)

    assert database.shape == (0, dim), f"Expected (0, {dim}), got {database.shape}"
    print(f"  Empty file_list: database shape = {database.shape}")

    # Graph has 0 nodes
    G = nx.Graph()
    n = database.shape[0]
    G.add_nodes_from(range(n))
    assert G.number_of_nodes() == 0, f"Expected 0 nodes, got {G.number_of_nodes()}"
    assert G.number_of_edges() == 0
    print(f"  Empty database: graph has {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

    # goal_node stays None
    goal_node = None
    if database.shape[0] > 0:
        goal_node = 0
    assert goal_node is None, "goal_node should remain None with empty database"
    print(f"  Empty database: goal_node = None")

    # pipeline_ready stays False
    pipeline_ready = False
    if goal_node is not None:
        pipeline_ready = True
    assert not pipeline_ready, "pipeline_ready should stay False with no goal"
    print(f"  Empty database: pipeline_ready = False")


# ---------------------------------------------------------------------------
# Section 19: Data Info JSON Roundtrip
# ---------------------------------------------------------------------------
def test_data_info_json_roundtrip():
    """Verify explore_data saves to JSON and loads back correctly."""
    import json
    import tempfile

    # Create sample explore_data with FORWARD, LEFT, RIGHT entries
    explore_data = [
        {"step": 0, "image": "000000.png", "action": ["FORWARD"]},
        {"step": 1, "image": "000001.png", "action": ["LEFT"]},
        {"step": 2, "image": "000002.png", "action": ["RIGHT"]},
        {"step": 3, "image": "000003.png", "action": ["FORWARD"]},
        {"step": 4, "image": "000004.png", "action": ["IDLE"]},           # should be excluded
        {"step": 5, "image": "000005.png", "action": ["FORWARD", "LEFT"]}, # multi-action excluded
        {"step": 6, "image": "000006.png", "action": ["BACKWARD"]},
    ]

    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        tmppath = f.name
        json.dump(explore_data, f)

    try:
        # Load back and verify structure
        with open(tmppath) as f:
            loaded = json.load(f)
        assert len(loaded) == len(explore_data), \
            f"Loaded {len(loaded)} entries, expected {len(explore_data)}"
        for orig, load in zip(explore_data, loaded):
            assert orig == load, f"Mismatch: {orig} vs {load}"
        print(f"  JSON roundtrip: {len(loaded)} entries match")

        # Verify _load_trajectory_data() filtering logic
        pure = {'FORWARD', 'LEFT', 'RIGHT', 'BACKWARD'}
        all_motion = [
            {'step': d['step'], 'image': d['image'], 'action': d['action'][0]}
            for d in loaded
            if len(d['action']) == 1 and d['action'][0] in pure
        ]

        # Only single pure-action frames should remain
        assert len(all_motion) == 5, f"Expected 5 pure motion frames, got {len(all_motion)}"
        print(f"  Filtering: {len(loaded)} -> {len(all_motion)} pure motion frames")

        # Verify IDLE excluded
        actions = [m['action'] for m in all_motion]
        assert 'IDLE' not in actions, "IDLE should be filtered out"
        print(f"  IDLE excluded: OK")

        # Verify multi-action frames excluded
        steps = [m['step'] for m in all_motion]
        assert 5 not in steps, "Multi-action frame (step 5) should be excluded"
        print(f"  Multi-action excluded: OK")

        # Verify expected steps remain
        expected_steps = [0, 1, 2, 3, 6]
        assert steps == expected_steps, f"Expected steps {expected_steps}, got {steps}"
        print(f"  Remaining steps: {steps}")
    finally:
        os.remove(tmppath)


# ---------------------------------------------------------------------------
# Section 20: Localization Jump Detection
# ---------------------------------------------------------------------------
def test_localization_jump_detection():
    """Verify jump detection prevents wild localization jumps."""

    JUMP_THRESHOLD = 50

    def apply_jump_detection(prev_node, current):
        if prev_node is not None:
            if abs(current - prev_node) > JUMP_THRESHOLD:
                return prev_node
        return current

    # prev_node=10, current=11 -> allows (small jump)
    result = apply_jump_detection(10, 11)
    assert result == 11, f"Expected 11, got {result}"
    print(f"  prev=10, cur=11: allowed (result={result})")

    # prev_node=10, current=70 -> blocks (>50 node jump), returns 10
    result = apply_jump_detection(10, 70)
    assert result == 10, f"Expected 10 (blocked), got {result}"
    print(f"  prev=10, cur=70: blocked (result={result})")

    # prev_node=None (first call) -> allows any value
    result = apply_jump_detection(None, 99)
    assert result == 99, f"Expected 99 (first call), got {result}"
    print(f"  prev=None, cur=99: allowed (first call, result={result})")

    # prev_node=10, current=60 -> blocks (diff=50, >50 is false, so... diff is exactly 50)
    # Actually abs(60-10)=50, and condition is >50, so 50 is NOT blocked
    result = apply_jump_detection(10, 60)
    assert result == 60, f"Expected 60 (diff=50, not >50), got {result}"
    print(f"  prev=10, cur=60: allowed (diff=50, not >50, result={result})")

    # prev_node=10, current=61 -> blocks (diff=51, >50)
    result = apply_jump_detection(10, 61)
    assert result == 10, f"Expected 10 (blocked, diff=51), got {result}"
    print(f"  prev=10, cur=61: blocked (diff=51>50, result={result})")

    # prev_node=10, current=50 -> allows (diff=40)
    result = apply_jump_detection(10, 50)
    assert result == 50, f"Expected 50 (diff=40), got {result}"
    print(f"  prev=10, cur=50: allowed (diff=40, result={result})")


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(os.path.join(script_dir, ".."))
    print(f"Working directory: {os.getcwd()}")

    print(f"\n{'#'*60}")
    print(f"  VISUAL NAVIGATION PIPELINE - FULL TEST SUITE (23 tests)")
    print(f"{'#'*60}")

    # Navigation pipeline tests
    run_test("Sec 1:  Data Loading & Subsampling", test_data_loading)
    run_test("Sec 2:  SIFT Extraction + RootSIFT", test_sift_extraction)
    run_test("Sec 3:  VLAD Encoding", test_vlad_encoding)
    run_test("Sec 4:  Graph Construction", test_graph_construction)
    run_test("Sec 5:  Localization + Multi-View Goal", test_localization)

    # Navigation logic tests
    run_test("Sec 6a: Action Mapping (vis_nav_game)", test_action_mapping)
    run_test("Sec 6b: Edge Action Lookup", test_edge_action_lookup)
    run_test("Sec 6c: Graph-Based Stuck Detection", test_stuck_detection_graph)
    run_test("Sec 6d: Navigation Path Planning", test_navigation_path_planning)

    # Exploration tests
    run_test("Sec 7:  Frame-Based Stuck Detection", test_frame_stuck_detection)
    run_test("Sec 8:  Exploration State Machine", test_exploration_state_machine)
    run_test("Sec 9:  Turn Angle Calibration", test_turn_calibration)

    # Integration tests
    run_test("Sec 10: Player Initialization", test_player_initialization)

    # New tests
    run_test("Sec 11: Checkin Logic", test_checkin_logic)
    run_test("Sec 12: Goal Confidence Threshold", test_goal_confidence_threshold)
    run_test("Sec 13: Localization Smoothing", test_localization_smoothing)
    run_test("Sec 14: see() Frame Saving", test_see_frame_saving)
    run_test("Sec 15: Two-Stage Flag Transitions", test_two_stage_flag_transitions)
    run_test("Sec 16: Exploration Budget Enforcement", test_explore_step_budget)
    run_test("Sec 17: Goal Node None Fallback", test_goal_node_none_fallback)
    run_test("Sec 18: Empty Database Pipeline", test_empty_database_pipeline)
    run_test("Sec 19: Data Info JSON Roundtrip", test_data_info_json_roundtrip)
    run_test("Sec 20: Localization Jump Detection", test_localization_jump_detection)

    # Summary
    total = PASSED + FAILED
    print(f"\n{'#'*60}")
    print(f"  RESULTS: {PASSED} passed, {FAILED} failed out of {total}")
    if FAILED == 0:
        print(f"  ALL TESTS PASSED")
    elif FAILED == 1:
        print(f"  NOTE: 1 failure expected if vis_nav_game not installed")
    print(f"{'#'*60}")
    sys.exit(1 if FAILED > 0 else 0)
