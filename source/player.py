"""
Autonomous visual navigation player.

Pipeline: RootSIFT → KMeans codebook → VLAD → cosine similarity graph → Dijkstra → auto-navigate

Game flow:
  - Engine may skip exploration (NAV_START_TIME in past) and go straight to navigation.
  - In that case, we explore during navigation phase first, then build pipeline and navigate.
  - If exploration phase runs, we save frames there and build pipeline in pre_navigation().

Note: pickle is used for SIFT/codebook caching (trusted local data only, same as baseline.py).
"""

from vis_nav_game import Player, Action, Phase
import pygame
import cv2
import numpy as np
import os
import json
import pickle
import networkx as nx
from sklearn.cluster import KMeans
from collections import deque
from enum import Enum


class ExploreState(Enum):
    """State machine states for automated exploration."""
    FORWARD = "forward"           # Try to move forward
    TURN_LEFT = "turn_left"       # Turning left (wall ahead)
    TURN_RIGHT = "turn_right"     # Turning right (checking side corridor)
    CHECK_RIGHT = "check_right"   # Periodic right check for side corridors
    REVERSE = "reverse"           # 180° turn (dead end)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CACHE_DIR = "cache"
IMAGE_DIR = "data/images/"
DATA_INFO_PATH = "data/data_info.json"

# Graph construction
TEMPORAL_WEIGHT = 1.0
VISUAL_WEIGHT_BASE = 2.0
VISUAL_WEIGHT_SCALE = 3.0
MIN_SHORTCUT_GAP = 50

# Autonomous navigation
REPLAN_INTERVAL = 10        # re-localize every N frames
CHECKIN_THRESHOLD = 3       # check in when within N hops
STUCK_THRESHOLD = 5         # same node N times → stuck
ACTION_HOLD_FRAMES = 5      # hold each action for N frames

# Exploration (wall-following)
TURN_STEPS_90 = 12          # number of LEFT/RIGHT actions for 90° turn
TURN_STEPS_180 = 24         # number of actions for 180° turn
CHECK_RIGHT_INTERVAL = 15   # check right side every N forward steps
STUCK_MSE_THRESHOLD = 100   # MSE below this = stuck (frames too similar)
STUCK_FRAME_SIZE = (80, 60) # resize frames for fast comparison

# Exploration budget (when exploring during navigation phase)
EXPLORE_STEPS = 5000        # number of steps to explore before building pipeline

os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# VLAD Feature Extraction (from baseline.py)
# pickle is used here for caching locally-generated SIFT descriptors and
# KMeans codebooks to disk — same pattern as the course-provided baseline.py.
# These files are only read back by the same code that wrote them.
# ---------------------------------------------------------------------------
class VLADExtractor:
    """RootSIFT + VLAD with intra-normalization and power normalization."""

    def __init__(self, n_clusters: int = 128):
        self.n_clusters = n_clusters
        self.sift = cv2.SIFT_create()
        self.codebook = None
        self._sift_cache: dict = {}

    @property
    def dim(self) -> int:
        return self.n_clusters * 128

    @staticmethod
    def _root_sift(des: np.ndarray) -> np.ndarray:
        des = des / np.sum(des, axis=1, keepdims=True)
        return np.sqrt(des)

    def _des_to_vlad(self, des: np.ndarray) -> np.ndarray:
        labels = self.codebook.predict(des)
        centers = self.codebook.cluster_centers_
        k = self.codebook.n_clusters
        vlad = np.zeros((k, des.shape[1]))
        for i in range(k):
            mask = labels == i
            if np.any(mask):
                vlad[i] = np.sum(des[mask] - centers[i], axis=0)
                norm = np.linalg.norm(vlad[i])
                if norm > 0:
                    vlad[i] /= norm
        vlad = vlad.ravel()
        vlad = np.sign(vlad) * np.sqrt(np.abs(vlad))
        norm = np.linalg.norm(vlad)
        if norm > 0:
            vlad /= norm
        return vlad

    def load_sift_cache(self, file_list: list, subsample_rate: int):
        cache_file = os.path.join(CACHE_DIR, f"sift_ss{subsample_rate}.pkl")
        if os.path.exists(cache_file):
            print(f"Loading cached SIFT from {cache_file}")
            with open(cache_file, "rb") as f:
                self._sift_cache = pickle.load(f)
            if all(fname in self._sift_cache for fname in file_list):
                return
            print("  Cache incomplete, re-extracting...")

        print(f"Extracting SIFT for {len(file_list)} images...")
        self._sift_cache = {}
        for i, fname in enumerate(file_list):
            img = cv2.imread(os.path.join(IMAGE_DIR, fname))
            _, des = self.sift.detectAndCompute(img, None)
            if des is not None:
                self._sift_cache[fname] = self._root_sift(des)
            if (i + 1) % 100 == 0:
                print(f"  SIFT: {i+1}/{len(file_list)}")
        with open(cache_file, "wb") as f:
            pickle.dump(self._sift_cache, f)
        print(f"  Saved {len(self._sift_cache)} descriptors -> {cache_file}")

    def build_vocabulary(self, file_list: list):
        cache_file = os.path.join(CACHE_DIR, f"codebook_k{self.n_clusters}.pkl")
        if os.path.exists(cache_file):
            print(f"Loading cached codebook from {cache_file}")
            with open(cache_file, "rb") as f:
                self.codebook = pickle.load(f)
            return

        des_list = [self._sift_cache[f] for f in file_list if f in self._sift_cache]
        if len(des_list) == 0:
            print("WARNING: No SIFT descriptors to build vocabulary from!")
            return
        all_des = np.vstack(des_list)
        print(f"Fitting KMeans (k={self.n_clusters}) on {len(all_des)} descriptors...")
        self.codebook = KMeans(
            n_clusters=self.n_clusters, init='k-means++',
            n_init=3, max_iter=300, tol=1e-4, verbose=1, random_state=42,
        ).fit(all_des)
        print(f"  {self.codebook.n_iter_} iters, inertia={self.codebook.inertia_:.0f}")
        with open(cache_file, "wb") as f:
            pickle.dump(self.codebook, f)

    def extract(self, img: np.ndarray) -> np.ndarray:
        _, des = self.sift.detectAndCompute(img, None)
        if des is None or len(des) == 0:
            return np.zeros(self.dim)
        return self._des_to_vlad(self._root_sift(des))

    def extract_batch(self, file_list: list) -> np.ndarray:
        vectors = []
        for i, fname in enumerate(file_list):
            if fname in self._sift_cache and len(self._sift_cache[fname]) > 0:
                vectors.append(self._des_to_vlad(self._sift_cache[fname]))
            else:
                vectors.append(np.zeros(self.dim))
            if (i + 1) % 100 == 0:
                print(f"  VLAD: {i+1}/{len(file_list)}")
        return np.array(vectors)


# ---------------------------------------------------------------------------
# Player
# ---------------------------------------------------------------------------
class KeyboardPlayerPyGame(Player):

    def __init__(self, n_clusters: int = 128, subsample_rate: int = 5,
                 top_k_shortcuts: int = 30):
        self.fpv = None
        self.last_act = Action.IDLE
        self.screen = None
        self.keymap = None
        super().__init__()

        self.subsample_rate = subsample_rate
        self.top_k_shortcuts = top_k_shortcuts

        # Trajectory data (loaded in pre_navigation)
        self.motion_frames = []
        self.file_list = []

        # VLAD pipeline
        self.extractor = VLADExtractor(n_clusters=n_clusters)
        self.database = None
        self.G = None
        self.goal_node = None

        # Autonomous navigation state
        self.nav_tick = 0
        self.current_action = Action.IDLE
        self.action_hold_counter = 0
        self.node_history = deque(maxlen=STUCK_THRESHOLD)

        # Exploration state (wall-following)
        self.explore_state = ExploreState.FORWARD
        self.prev_frame = None              # previous frame for stuck detection
        self.forward_count = 0              # steps since last turn
        self.turn_counter = 0               # count rotation steps
        self.consecutive_stuck = 0          # stuck attempts (for dead-end detection)
        self.manual_mode = False            # keyboard override

        # Navigation stuck detection (frame-based)
        self.nav_stuck_frames = 0           # consecutive frames physically stuck

        # Exploration frame saving
        self.explore_step = 0               # exploration step counter
        self.explore_data = []              # metadata for data_info.json
        self.last_explore_action = 'IDLE'   # action taken this step (for saving)

        # Two-stage navigation: explore first, then navigate
        # If exploration phase ran, pipeline_ready will be True after pre_navigation()
        # If exploration was skipped, we explore during navigation phase first
        self.pipeline_ready = False
        self.exploring_in_nav = False       # True = currently exploring during nav phase
        self.low_confidence_goal = False
        self._prev_sims = None
        self._prev_node = None

    # --- Game engine hooks ---

    def reset(self):
        self.fpv = None
        self.last_act = Action.IDLE
        self.screen = None
        pygame.init()
        self.keymap = {
            pygame.K_LEFT: Action.LEFT,
            pygame.K_RIGHT: Action.RIGHT,
            pygame.K_UP: Action.FORWARD,
            pygame.K_DOWN: Action.BACKWARD,
            pygame.K_SPACE: Action.CHECKIN,
            pygame.K_ESCAPE: Action.QUIT,
        }

    def pre_exploration(self):
        self.explore_data = []
        self.explore_step = 0
        self.manual_mode = False
        self.exploring_in_nav = False
        K = self.get_camera_intrinsic_matrix()
        print(f'K={K}')

    def pre_navigation(self):
        super().pre_navigation()
        # Save exploration data to disk if we collected any during exploration phase
        if self.explore_data:
            with open(DATA_INFO_PATH, 'w') as f:
                json.dump(self.explore_data, f)
            print(f"Saved {len(self.explore_data)} exploration frames to {DATA_INFO_PATH}")

        # Check if we have exploration data (from exploration phase or previous run)
        if os.path.exists(DATA_INFO_PATH):
            self._build_pipeline()
        else:
            # No exploration data — we need to explore during navigation phase
            print("No exploration data found. Will explore during navigation phase first.")
            self.exploring_in_nav = True
            self.explore_data = []
            self.explore_step = 0
            self.explore_state = ExploreState.FORWARD

    def _build_pipeline(self):
        """Build the full VLAD navigation pipeline from exploration data."""
        self.database = None
        self.G = None
        self.goal_node = None
        self._load_trajectory_data()
        self._build_database()
        self._build_graph()
        self._setup_goal()
        if self.goal_node is not None:
            self.pipeline_ready = True
            self.exploring_in_nav = False
            print("=== AUTONOMOUS NAVIGATION STARTED ===")
        else:
            print("WARNING: Pipeline build failed (no goal). Continuing exploration...")

    def _finish_exploration_in_nav(self):
        """Called when exploration budget is exhausted during navigation phase."""
        print(f"\n=== EXPLORATION COMPLETE ({self.explore_step} frames) ===")
        print("Building navigation pipeline...")
        with open(DATA_INFO_PATH, 'w') as f:
            json.dump(self.explore_data, f)
        print(f"Saved {len(self.explore_data)} frames to {DATA_INFO_PATH}")
        self._build_pipeline()

    def act(self):
        # Handle pygame events (keep window alive)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return Action.QUIT
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return Action.QUIT
                if not self.pipeline_ready and event.key in self.keymap:
                    self.manual_mode = True
                    self.last_act |= self.keymap[event.key]
                elif not self.pipeline_ready:
                    self.show_target_images()
            if event.type == pygame.KEYUP:
                if not self.pipeline_ready and event.key in self.keymap:
                    self.last_act ^= self.keymap[event.key]

        # If still exploring (either in exploration phase or nav phase)
        if not self.pipeline_ready:
            # Check if exploration budget is exhausted (only during nav-phase exploration)
            if self.exploring_in_nav and self.explore_step >= EXPLORE_STEPS:
                self._finish_exploration_in_nav()
                if self.pipeline_ready:
                    return self._auto_navigate()
                return Action.FORWARD

            if self.manual_mode:
                action = self.last_act
            else:
                action = self._explore_act()

            ACTION_NAMES = {
                Action.FORWARD: 'FORWARD', Action.BACKWARD: 'BACKWARD',
                Action.LEFT: 'LEFT', Action.RIGHT: 'RIGHT',
                Action.CHECKIN: 'CHECKIN', Action.IDLE: 'IDLE',
            }
            self.last_explore_action = ACTION_NAMES.get(action, 'IDLE')
            return action

        # Navigation: autonomous control
        return self._auto_navigate()

    def see(self, fpv):
        if fpv is None or len(fpv.shape) < 3:
            return

        # Store previous frame for stuck detection (before updating self.fpv)
        if self.fpv is not None:
            self.prev_frame = self.fpv.copy()

        self.fpv = fpv

        # Save frames during exploration (regardless of which game phase we're in)
        if not self.pipeline_ready:
            fname = f"{self.explore_step:06d}.png"
            cv2.imwrite(os.path.join(IMAGE_DIR, fname), fpv)
            self.explore_data.append({
                'step': self.explore_step,
                'image': fname,
                'action': [self.last_explore_action],
            })
            self.explore_step += 1
            if self.explore_step % 500 == 0:
                print(f"Exploration: {self.explore_step} frames saved")

        if self.screen is None:
            h, w, _ = fpv.shape
            self.screen = pygame.display.set_mode((w, h))

        pygame.display.set_caption("KeyboardPlayer:fpv")
        rgb = fpv[:, :, ::-1]
        surface = pygame.image.frombuffer(rgb.tobytes(), rgb.shape[1::-1], 'RGB')
        self.screen.blit(surface, (0, 0))
        pygame.display.update()

    def set_target_images(self, images):
        super().set_target_images(images)
        self.show_target_images()

    # --- Section 1: Data Loading ---

    def _load_trajectory_data(self):
        if not os.path.exists(DATA_INFO_PATH):
            print(f"WARNING: {DATA_INFO_PATH} not found!")
            return
        with open(DATA_INFO_PATH) as f:
            raw = json.load(f)
        pure = {'FORWARD', 'LEFT', 'RIGHT', 'BACKWARD'}
        all_motion = [
            {'step': d['step'], 'image': d['image'], 'action': d['action'][0]}
            for d in raw
            if len(d['action']) == 1 and d['action'][0] in pure
        ]
        self.motion_frames = all_motion[::self.subsample_rate]
        self.file_list = [m['image'] for m in self.motion_frames]
        print(f"Frames: {len(all_motion)} total, "
              f"{len(self.motion_frames)} after {self.subsample_rate}x subsample")

    # --- Sections 2-3: VLAD Database ---

    def _build_database(self):
        if len(self.file_list) == 0:
            print("WARNING: No exploration frames to build database from!")
            self.database = np.zeros((0, self.extractor.dim))
            return
        self.extractor.load_sift_cache(self.file_list, self.subsample_rate)
        self.extractor.build_vocabulary(self.file_list)
        if self.extractor.codebook is None:
            print("WARNING: No codebook built, skipping database extraction!")
            self.database = np.zeros((0, self.extractor.dim))
            return
        self.database = self.extractor.extract_batch(self.file_list)
        print(f"Database: {self.database.shape}")

    # --- Section 4: Graph Construction ---

    def _build_graph(self):
        n = len(self.database)
        if n == 0:
            print("WARNING: Empty database, cannot build graph!")
            self.G = nx.Graph()
            return
        self.G = nx.Graph()
        self.G.add_nodes_from(range(n))

        for i in range(n - 1):
            self.G.add_edge(i, i + 1, weight=TEMPORAL_WEIGHT, edge_type="temporal")

        print("Computing similarity matrix...")
        sim = self.database @ self.database.T
        np.fill_diagonal(sim, -2)
        for i in range(n):
            lo = max(0, i - MIN_SHORTCUT_GAP)
            hi = min(n, i + MIN_SHORTCUT_GAP + 1)
            sim[i, lo:hi] = -2
        sim[~np.triu(np.ones((n, n), dtype=bool), k=1)] = -2

        flat = sim.ravel()
        top_k = self.top_k_shortcuts
        top_idx = np.argpartition(flat, -top_k)[-top_k:]
        top_idx = top_idx[np.argsort(-flat[top_idx])]

        print(f"Top-{top_k} shortcuts (min_gap={MIN_SHORTCUT_GAP}):")
        for rank, fi in enumerate(top_idx):
            i, j = divmod(int(fi), n)
            s = float(flat[fi])
            d = float(np.sqrt(max(0, 2 - 2 * s)))
            self.G.add_edge(i, j,
                            weight=VISUAL_WEIGHT_BASE + VISUAL_WEIGHT_SCALE * d,
                            edge_type="visual")
            if rank < 5:
                print(f"  #{rank+1}: {i}<->{j} gap={abs(j-i)} d={d:.4f}")

        print(f"Graph: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges")

    # --- Section 5: Localization + Goal ---

    def _setup_goal(self):
        if self.database is None or len(self.database) == 0:
            print("WARNING: Empty database, cannot match goal!")
            return
        if self.extractor.codebook is None:
            print("WARNING: No codebook, cannot match goal!")
            return
        targets = self.get_target_images()
        if not targets:
            print("WARNING: No target images available!")
            return

        print(f"Matching goal using {len(targets)} target views...")

        all_sims = []
        view_names = ['front', 'left', 'back', 'right']
        for i, target in enumerate(targets):
            vlad = self.extractor.extract(target)
            sims = self.database @ vlad
            all_sims.append(sims)
            best_node = int(np.argmax(sims))
            best_sim = float(sims[best_node])
            print(f"  {view_names[i]}: best node {best_node}, sim={best_sim:.4f}")

        avg_sims = np.mean(all_sims, axis=0)
        self.goal_node = int(np.argmax(avg_sims))
        avg_sim = float(avg_sims[self.goal_node])
        d = float(np.sqrt(max(0, 2 - 2 * avg_sim)))

        consensus = sum(1 for sims in all_sims
                        if abs(int(np.argmax(sims)) - self.goal_node) <= 5)

        self.low_confidence_goal = avg_sim < 0.25
        if self.low_confidence_goal:
            print(f"WARNING: Low goal confidence! Target may not be in exploration data.")

        print(f"Goal: node {self.goal_node} (avg_sim={avg_sim:.4f}, d={d:.4f}, consensus={consensus}/4)")

    def _get_current_node(self) -> int:
        feat = self.extractor.extract(self.fpv)
        sims = self.database @ feat

        # Temporal smoothing: blend with previous localization
        if hasattr(self, '_prev_sims') and self._prev_sims is not None:
            sims = 0.6 * sims + 0.4 * self._prev_sims
        self._prev_sims = sims.copy()

        cur = int(np.argmax(sims))

        # Jump detection: if localization jumps > 50 nodes, trust previous
        if hasattr(self, '_prev_node') and self._prev_node is not None:
            if abs(cur - self._prev_node) > 50:
                cur = self._prev_node
        self._prev_node = cur

        return cur

    def _get_path(self, start: int) -> list:
        try:
            return nx.shortest_path(self.G, start, self.goal_node, weight="weight")
        except nx.NetworkXNoPath:
            return [start]

    def _edge_action(self, a: int, b: int) -> str:
        REVERSE = {'FORWARD': 'BACKWARD', 'BACKWARD': 'FORWARD',
                    'LEFT': 'RIGHT', 'RIGHT': 'LEFT'}
        if b == a + 1 and a < len(self.motion_frames):
            return self.motion_frames[a]['action']
        elif b == a - 1 and b < len(self.motion_frames):
            return REVERSE.get(self.motion_frames[b]['action'], '?')
        return '?'

    # --- Section 6: Autonomous Navigation ---

    def _auto_navigate(self):
        ACTION_MAP = {
            'FORWARD': Action.FORWARD,
            'BACKWARD': Action.BACKWARD,
            'LEFT': Action.LEFT,
            'RIGHT': Action.RIGHT,
        }

        if self.fpv is None or self.goal_node is None:
            return Action.IDLE

        if self.action_hold_counter > 0:
            self.action_hold_counter -= 1
            return self.current_action

        cur = self._get_current_node()
        self.node_history.append(cur)
        path = self._get_path(cur)
        hops = len(path) - 1

        if hops <= CHECKIN_THRESHOLD:
            targets = self.get_target_images()
            if targets and len(targets) > 0:
                fpv_vlad = self.extractor.extract(self.fpv)
                front_vlad = self.extractor.extract(targets[0])
                visual_sim = float(fpv_vlad @ front_vlad)
                sim_threshold_high = 0.35 if self.low_confidence_goal else 0.25
                sim_threshold_low = 0.35 if self.low_confidence_goal else 0.15
                if (hops <= 1 and visual_sim > sim_threshold_high) or (hops == 0 and visual_sim > sim_threshold_low):
                    print(f"CHECKIN! node {cur}, goal {self.goal_node}, {hops} hops, sim={visual_sim:.3f}")
                    return Action.CHECKIN
                else:
                    print(f"Near goal but low visual sim={visual_sim:.3f}, continuing...")
            else:
                print(f"CHECKIN! Current node {cur}, goal {self.goal_node}, {hops} hops away")
                return Action.CHECKIN

        if (len(self.node_history) == STUCK_THRESHOLD and
                len(set(self.node_history)) == 1):
            print(f"STUCK at node {cur}, taking random action")
            self.node_history.clear()
            random_action = np.random.choice([
                Action.FORWARD, Action.LEFT, Action.RIGHT, Action.BACKWARD
            ])
            self.current_action = random_action
            self.action_hold_counter = ACTION_HOLD_FRAMES * 2
            return self.current_action

        if self._is_stuck(self.fpv, self.prev_frame):
            self.nav_stuck_frames += 1
            if self.nav_stuck_frames > 10:
                print(f"NAV STUCK: {self.nav_stuck_frames} frames, backing up + turning")
                self.nav_stuck_frames = 0
                if np.random.random() < 0.5:
                    self.current_action = Action.BACKWARD
                else:
                    self.current_action = np.random.choice([Action.LEFT, Action.RIGHT])
                self.action_hold_counter = ACTION_HOLD_FRAMES * 3
                return self.current_action
        else:
            self.nav_stuck_frames = 0

        if hops == 0:
            return Action.CHECKIN
        next_node = path[1]
        edge_data = self.G[cur][next_node]
        edge_type = edge_data.get("edge_type", "temporal")

        if edge_type == "visual":
            if len(path) > 2:
                after_jump = path[2]
                action_str = self._edge_action(next_node, after_jump)
            else:
                action_str = 'FORWARD'
        else:
            action_str = self._edge_action(cur, next_node)

        self.current_action = ACTION_MAP.get(action_str, Action.FORWARD)
        self.action_hold_counter = ACTION_HOLD_FRAMES

        self.nav_tick += 1
        if self.nav_tick % 10 == 0:
            print(f"Nav tick {self.nav_tick}: node {cur} -> goal {self.goal_node}, "
                  f"{hops} hops, action={action_str}")

        return self.current_action

    # --- Section 7: Exploration (Wall-Following) ---

    def _is_stuck(self, current_frame: np.ndarray, previous_frame: np.ndarray) -> bool:
        if current_frame is None or previous_frame is None:
            return False
        gray_cur = cv2.cvtColor(current_frame, cv2.COLOR_BGR2GRAY)
        gray_prev = cv2.cvtColor(previous_frame, cv2.COLOR_BGR2GRAY)
        gray_cur = cv2.resize(gray_cur, STUCK_FRAME_SIZE)
        gray_prev = cv2.resize(gray_prev, STUCK_FRAME_SIZE)
        mse = np.mean((gray_cur.astype(np.float32) - gray_prev.astype(np.float32)) ** 2)
        return mse < STUCK_MSE_THRESHOLD

    def _explore_act(self) -> Action:
        stuck = self._is_stuck(self.fpv, self.prev_frame)

        if self.explore_state == ExploreState.FORWARD:
            if stuck:
                self.consecutive_stuck += 1
                if self.consecutive_stuck >= 3:
                    self.explore_state = ExploreState.REVERSE
                    self.turn_counter = 0
                    return Action.LEFT
                else:
                    self.explore_state = ExploreState.TURN_LEFT
                    self.turn_counter = 0
                    return Action.LEFT
            else:
                self.consecutive_stuck = 0
                self.forward_count += 1
                if self.forward_count >= CHECK_RIGHT_INTERVAL:
                    self.forward_count = 0
                    self.explore_state = ExploreState.CHECK_RIGHT
                    self.turn_counter = 0
                    return Action.RIGHT
                return Action.FORWARD

        elif self.explore_state == ExploreState.TURN_LEFT:
            self.turn_counter += 1
            if self.turn_counter >= TURN_STEPS_90:
                self.explore_state = ExploreState.FORWARD
                return Action.FORWARD
            return Action.LEFT

        elif self.explore_state == ExploreState.TURN_RIGHT:
            self.turn_counter += 1
            if self.turn_counter >= TURN_STEPS_90:
                self.explore_state = ExploreState.FORWARD
                return Action.FORWARD
            return Action.RIGHT

        elif self.explore_state == ExploreState.CHECK_RIGHT:
            self.turn_counter += 1
            if self.turn_counter >= TURN_STEPS_90:
                if stuck:
                    self.explore_state = ExploreState.TURN_LEFT
                    self.turn_counter = 0
                    return Action.LEFT
                else:
                    self.explore_state = ExploreState.FORWARD
                    self.consecutive_stuck = 0
                    return Action.FORWARD
            return Action.RIGHT

        elif self.explore_state == ExploreState.REVERSE:
            self.turn_counter += 1
            if self.turn_counter >= TURN_STEPS_180:
                self.explore_state = ExploreState.FORWARD
                self.consecutive_stuck = 0
                return Action.FORWARD
            return Action.LEFT

        return Action.FORWARD

    # --- Display ---

    def show_target_images(self):
        targets = self.get_target_images()
        if targets is None or len(targets) <= 0:
            return
        hor1 = cv2.hconcat(targets[:2])
        hor2 = cv2.hconcat(targets[2:])
        concat_img = cv2.vconcat([hor1, hor2])

        w, h = concat_img.shape[:2]
        color = (0, 0, 0)
        concat_img = cv2.line(concat_img, (int(h/2), 0), (int(h/2), w), color, 2)
        concat_img = cv2.line(concat_img, (0, int(w/2)), (h, int(w/2)), color, 2)

        font = cv2.FONT_HERSHEY_SIMPLEX
        line = cv2.LINE_AA
        size = 0.75
        stroke = 1
        cv2.putText(concat_img, 'Front View', (10, 25), font, size, color, stroke, line)
        cv2.putText(concat_img, 'Left View', (int(h/2) + 10, 25), font, size, color, stroke, line)
        cv2.putText(concat_img, 'Back View', (10, int(w/2) + 25), font, size, color, stroke, line)
        cv2.putText(concat_img, 'Right View', (int(h/2) + 10, int(w/2) + 25), font, size, color, stroke, line)

        cv2.imshow('KeyboardPlayer:target_images', concat_img)
        cv2.imwrite('target.jpg', concat_img)
        cv2.waitKey(1)


if __name__ == "__main__":
    import logging
    logging.basicConfig(filename='vis_nav_player.log', filemode='w', level=logging.INFO,
                        format='%(asctime)s - %(levelname)s: %(message)s', datefmt='%d-%b-%y %H:%M:%S')
    import vis_nav_game as vng
    logging.info(f'player.py is using vis_nav_game {vng.core.__version__}')
    vng.play(the_player=KeyboardPlayerPyGame())
