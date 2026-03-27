"""
Unit tests for the visual navigation pipeline.
Run: conda activate game && cd vis_nav_player && python source/test_pipeline.py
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
# Section 1: Data Loading
# ---------------------------------------------------------------------------
def test_data_loading():
    """Verify exploration data exists and has correct structure."""
    import json

    if not os.path.exists("data/data_info.json"):
        print("  SKIPPED: No exploration data yet (run the game first)")
        return

    with open("data/data_info.json") as f:
        raw = json.load(f)
    assert len(raw) > 0, "data_info.json is empty"
    print(f"  Total frames: {len(raw)}")

    # Check required keys
    for d in raw[:5]:
        assert 'step' in d, f"Missing 'step' key"
        assert 'image' in d, f"Missing 'image' key"
        assert 'action' in d, f"Missing 'action' key"
    print(f"  Keys OK: step, image, action")

    # Check images exist
    sample = raw[:10]
    for d in sample:
        path = f"data/images/{d['image']}"
        assert os.path.exists(path), f"Missing: {path}"
    print(f"  Sample images exist on disk")

    # Check subsampling
    pure = {'FORWARD', 'LEFT', 'RIGHT', 'BACKWARD'}
    all_motion = [d for d in raw if len(d['action']) == 1 and d['action'][0] in pure]
    rate = 5
    subsampled = all_motion[::rate]
    print(f"  Motion frames: {len(all_motion)}, after {rate}x subsample: {len(subsampled)}")


# ---------------------------------------------------------------------------
# Section 2: SIFT Feature Extraction
# ---------------------------------------------------------------------------
def test_sift_extraction():
    """Verify SIFT and RootSIFT work correctly."""
    import cv2

    # Use a real image if available, otherwise create synthetic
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

    # RootSIFT
    des_root = des / np.sum(des, axis=1, keepdims=True)
    des_root = np.sqrt(des_root)
    assert des_root.shape == des.shape, "RootSIFT changed shape"
    assert np.all(des_root >= 0), "RootSIFT has negative values"
    print(f"  RootSIFT: shape={des_root.shape}, min={des_root.min():.4f}, max={des_root.max():.4f}")

    # Cache round-trip
    import pickle
    os.makedirs("cache", exist_ok=True)
    with open("cache/_test.pkl", "wb") as f:
        pickle.dump({"test": des_root}, f)
    with open("cache/_test.pkl", "rb") as f:
        loaded = pickle.load(f)
    assert np.array_equal(loaded["test"], des_root), "Cache round-trip failed"
    os.remove("cache/_test.pkl")
    print(f"  Cache round-trip OK")


# ---------------------------------------------------------------------------
# Section 3: VLAD Encoding
# ---------------------------------------------------------------------------
def test_vlad_encoding():
    """Verify VLAD vectors are correctly computed."""
    from sklearn.cluster import KMeans

    np.random.seed(42)
    n_descriptors = 500
    n_clusters = 8
    des = np.random.rand(n_descriptors, 128).astype(np.float32)

    # Fit codebook
    codebook = KMeans(n_clusters=n_clusters, n_init=3, random_state=42).fit(des)
    assert codebook.cluster_centers_.shape == (n_clusters, 128)
    print(f"  Codebook: {n_clusters} clusters, inertia={codebook.inertia_:.0f}")

    # Compute VLAD
    sample = des[:50]
    labels = codebook.predict(sample)
    centers = codebook.cluster_centers_
    vlad = np.zeros((n_clusters, 128))
    for i in range(n_clusters):
        mask = labels == i
        if np.any(mask):
            vlad[i] = np.sum(sample[mask] - centers[i], axis=0)
            norm = np.linalg.norm(vlad[i])
            if norm > 0:
                vlad[i] /= norm
    vlad = vlad.ravel()
    vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
    norm = np.linalg.norm(vlad)
    if norm > 0:
        vlad /= norm

    assert vlad.shape == (n_clusters * 128,), f"Wrong shape: {vlad.shape}"
    assert abs(np.linalg.norm(vlad) - 1.0) < 1e-6, "Not unit-normalized"
    assert np.all(np.isfinite(vlad)), "Contains NaN/Inf"
    print(f"  VLAD dim: {vlad.shape[0]}, norm: {np.linalg.norm(vlad):.6f}")

    # Two different inputs should produce different VLADs
    sample2 = np.random.rand(50, 128).astype(np.float32)
    labels2 = codebook.predict(sample2)
    vlad2 = np.zeros((n_clusters, 128))
    for i in range(n_clusters):
        mask = labels2 == i
        if np.any(mask):
            vlad2[i] = np.sum(sample2[mask] - centers[i], axis=0)
            norm = np.linalg.norm(vlad2[i])
            if norm > 0:
                vlad2[i] /= norm
    vlad2 = vlad2.ravel()
    vlad2 = np.sign(vlad2) * np.sqrt(np.abs(vlad2))
    vlad2 /= np.linalg.norm(vlad2)

    similarity = float(vlad @ vlad2)
    assert similarity < 0.99, f"Two random VLADs too similar: {similarity}"
    print(f"  Cosine sim between two random VLADs: {similarity:.4f}")


# ---------------------------------------------------------------------------
# Section 4: Graph Construction
# ---------------------------------------------------------------------------
def test_graph_construction():
    """Verify graph structure and properties."""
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

    # Shortest path works
    path = nx.shortest_path(G, 0, n - 1, weight="weight")
    assert len(path) >= 2
    assert path[0] == 0 and path[-1] == n - 1
    print(f"  Shortest path 0->{n-1}: {len(path)} hops")

    # Visual edges respect min_gap
    visual_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_type") == "visual"]
    for u, v in visual_edges:
        assert abs(u - v) >= min_gap, f"Visual edge {u}-{v} too close"
    print(f"  Visual edges all respect min_gap={min_gap}")


# ---------------------------------------------------------------------------
# Section 5: Localization
# ---------------------------------------------------------------------------
def test_localization():
    """Verify goal matching and position localization."""
    np.random.seed(42)
    n, dim = 200, 1024
    database = np.random.randn(n, dim).astype(np.float32)
    database /= np.linalg.norm(database, axis=1, keepdims=True)

    # Goal matching with slight noise
    true_goal = 150
    target_vec = database[true_goal] + np.random.randn(dim) * 0.01
    target_vec /= np.linalg.norm(target_vec)
    sims = database @ target_vec
    predicted_goal = int(np.argmax(sims))
    assert predicted_goal == true_goal, f"Goal: predicted {predicted_goal}, expected {true_goal}"
    print(f"  Goal match: node {predicted_goal}, sim={sims[predicted_goal]:.4f}")

    # Position localization with slight noise
    true_pos = 50
    fpv_vec = database[true_pos] + np.random.randn(dim) * 0.01
    fpv_vec /= np.linalg.norm(fpv_vec)
    sims2 = database @ fpv_vec
    predicted_pos = int(np.argmax(sims2))
    assert predicted_pos == true_pos, f"Position: predicted {predicted_pos}, expected {true_pos}"
    print(f"  Position match: node {predicted_pos}, sim={sims2[predicted_pos]:.4f}")

    # Noisy localization — should be close even with noise
    noisy_vec = database[true_pos] + np.random.randn(dim) * 0.3
    noisy_vec /= np.linalg.norm(noisy_vec)
    sims3 = database @ noisy_vec
    predicted_noisy = int(np.argmax(sims3))
    error = abs(predicted_noisy - true_pos)
    print(f"  Noisy match: node {predicted_noisy}, error={error}")
    assert error < 30, f"Noisy localization error too high: {error}"


# ---------------------------------------------------------------------------
# Section 6: Navigation Logic
# ---------------------------------------------------------------------------
def test_action_mapping():
    """Verify action string to enum mapping."""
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


def test_edge_action_lookup():
    """Verify edge action lookup from motion_frames."""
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

    assert edge_action(0, 1) == 'FORWARD'
    assert edge_action(1, 2) == 'LEFT'
    assert edge_action(2, 1) == 'RIGHT'  # reverse of LEFT
    assert edge_action(0, 3) == '?'      # non-adjacent
    print(f"  Forward edge: OK")
    print(f"  Backward edge (reversed): OK")
    print(f"  Non-adjacent: returns '?'")


def test_stuck_detection():
    """Verify stuck detection logic."""
    from collections import deque

    threshold = 5
    history = deque(maxlen=threshold)

    # Not stuck
    for node in [10, 11, 12, 13, 14]:
        history.append(node)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert not is_stuck, "False positive: different nodes"

    # Stuck
    history.clear()
    for _ in range(threshold):
        history.append(42)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert is_stuck, "Missed stuck detection"

    # Almost stuck
    history.clear()
    for node in [42, 42, 42, 42, 43]:
        history.append(node)
    is_stuck = len(history) == threshold and len(set(history)) == 1
    assert not is_stuck, "False positive: one different"
    print(f"  Different nodes: not stuck")
    print(f"  Same node x{threshold}: stuck detected")
    print(f"  Almost same: not stuck")


# ---------------------------------------------------------------------------
# Section 7: Exploration (Frame-based Stuck Detection)
# ---------------------------------------------------------------------------
def test_frame_stuck_detection():
    """Verify frame comparison for stuck detection."""
    import cv2

    # Constants matching player.py
    STUCK_MSE_THRESHOLD = 100
    STUCK_FRAME_SIZE = (80, 60)

    def is_stuck(current_frame, previous_frame):
        """Local copy of _is_stuck logic for testing."""
        if current_frame is None or previous_frame is None:
            return False
        gray_cur = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        gray_prev = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
        gray_cur = cv2.resize(gray_cur, STUCK_FRAME_SIZE)
        gray_prev = cv2.resize(gray_prev, STUCK_FRAME_SIZE)
        mse = np.mean((gray_cur.astype(np.float32) - gray_prev.astype(np.float32)) ** 2)
        return mse < STUCK_MSE_THRESHOLD

    # 1. Identical frames → stuck
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    assert is_stuck(frame, frame.copy()) == True, "Identical frames should be stuck"
    print(f"  Identical frames: stuck detected")

    # 2. Very different frames → not stuck
    frame2 = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    assert is_stuck(frame, frame2) == False, "Random frames should not be stuck"
    print(f"  Very different frames: not stuck")

    # 3. Slightly different frames (small noise) → stuck
    frame3 = frame.copy()
    noise = np.random.randint(-5, 6, frame3.shape, dtype=np.int16)
    frame3 = np.clip(frame3.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    assert is_stuck(frame, frame3) == True, "Small noise should still be stuck"
    print(f"  Small noise: stuck detected")

    # 4. Shifted frame (simulates actual movement) → not stuck
    frame4 = np.roll(frame, 50, axis=1)  # shift 50px horizontally
    assert is_stuck(frame, frame4) == False, "Shifted frame should not be stuck"
    print(f"  Shifted frame (movement): not stuck")

    # 5. None handling
    assert is_stuck(None, frame) == False, "None frame should return False"
    assert is_stuck(frame, None) == False, "None frame should return False"
    print(f"  None handling: OK")


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Change to vis_nav_player directory for correct relative paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(os.path.join(script_dir, ".."))
    print(f"Working directory: {os.getcwd()}")

    run_test("Section 1: Data Loading", test_data_loading)
    run_test("Section 2: SIFT Extraction", test_sift_extraction)
    run_test("Section 3: VLAD Encoding", test_vlad_encoding)
    run_test("Section 4: Graph Construction", test_graph_construction)
    run_test("Section 5: Localization", test_localization)
    run_test("Section 6a: Action Mapping", test_action_mapping)
    run_test("Section 6b: Edge Action Lookup", test_edge_action_lookup)
    run_test("Section 6c: Stuck Detection", test_stuck_detection)
    run_test("Section 7: Frame Stuck Detection", test_frame_stuck_detection)

    print(f"\n{'='*60}")
    print(f"RESULTS: {PASSED} passed, {FAILED} failed out of {PASSED + FAILED}")
    print(f"{'='*60}")
    sys.exit(1 if FAILED > 0 else 0)
