# DQN for NOMA Handover Optimisation

Tái hiện bài báo:
> **"Enhancing NOMA Handover Performance Using Hybrid AI-Driven Modulated Deterministic Sequences"**
> Sumita Majhi, G Vasantha Reddy, Pinaki Mitra — arXiv:2602.13202v1, Feb 2026

---

## 1. Tóm tắt bài báo

### Vấn đề
Mạng NOMA (Non-Orthogonal Multiple Access) trong 5G cho phép nhiều user chia sẻ cùng tần số bằng cách phân biệt qua mức công suất. Tuy nhiên trong quá trình **handover** (chuyển giao giữa các Base Station), nhiễu tăng mạnh và tỉ lệ thất bại cao — đặc biệt ở tốc độ cao (60–120 km/h).

### Giải pháp đề xuất
Kết hợp **2 thành phần**:
1. **Gold-Walsh Hybrid Sequences** — giảm nhiễu tín hiệu
2. **DQN (Deep Q-Network)** — điều khiển thông minh thời gian thực

### Kết quả chính

| Chỉ số | Phương pháp đề xuất | Gold codes (baseline) | Cải thiện |
|---|---|---|---|
| Handover Success Rate | **95.2%** | 72.1% | +23.1 pp |
| Throughput | +28.4% | — | — |
| Giảm nhiễu | 41.3% | — | — |
| Convergence | ~4,200 episodes | — | 2–4× nhanh hơn |
| Decision latency | **2.3 ms** | — | << 3GPP 100–500 ms |

---

## 2. Kiến thức nền tảng

### 2.1 Reinforcement Learning (RL)

```
Agent quan sát state s
    → chọn action a
        → môi trường trả reward r và state mới s'
            → lặp lại
```

**Mục tiêu**: Tối đa hoá tổng reward tích luỹ dài hạn.

**MDP (Markov Decision Process)** = (S, A, P, R, γ)

| Ký hiệu | Ý nghĩa |
|---|---|
| S | Tập trạng thái |
| A | Tập hành động |
| P(s'\|s,a) | Xác suất chuyển trạng thái |
| R(s,a) | Hàm phần thưởng |
| γ ∈ (0,1) | Discount factor — ưu tiên reward gần hơn xa |

**Tính chất Markov**: Tương lai chỉ phụ thuộc state hiện tại, không phụ thuộc lịch sử.

---

### 2.2 Q-Learning

**Hàm Q*(s, a)** = tổng reward kỳ vọng khi ở state s, làm action a, rồi luôn chọn optimal:

```
Q*(s, a) = E[ r₀ + γ·r₁ + γ²·r₂ + ... ]
```

**Bellman equation** (tính chất đệ quy):

```
Q*(s, a) = r(s,a) + γ · max_{a'} Q*(s', a')
```

**Cập nhật Q-Learning**:

```
Q(s,a) ← Q(s,a) + α · [ r + γ·max_{a'} Q(s',a')  −  Q(s,a) ]
                              └── TD target ──┘   └─ TD error ─┘
```

**Vấn đề**: State space liên tục → bảng Q vô hạn → cần Neural Network.

---

### 2.3 DQN (Deep Q-Network)

Thay bảng Q bằng neural network: **Q(s, a; θ) ≈ Q*(s, a)**

**Kiến trúc mạng** (theo bài báo):
```
Input: s (7 features)
   → [Linear → BatchNorm → ReLU → Dropout] × 3
   → Output: Q-value cho tất cả 120 actions
```

**Loss function**:
```
L(θ) = E[ (y − Q(s,a;θ))² ]
y = r + γ · max_{a'} Q(s', a'; θ⁻)   ← dùng TARGET network
```

#### Hai kỹ thuật ổn định hoá:

**1. Experience Replay**
- Lưu (s, a, r, s') vào buffer D (capacity = 50,000)
- Mỗi bước train: sample **ngẫu nhiên** → phá vỡ tương quan thời gian
- Bài báo dùng **Prioritized ER**: ưu tiên sample có TD error lớn

```
P(i) = |δᵢ|^α / Σ |δⱼ|^α
```

**2. Target Network**
- Online network θ: cập nhật mỗi bước
- Target network θ⁻: cập nhật mỗi 1,000 episodes → mục tiêu y ổn định

#### ε-greedy Exploration:

```
Với xác suất ε   → random action (explore)
Với xác suất 1-ε → argmax Q(s,a) (exploit)

ε giảm dần: 1.0 → 0.01 theo εₜ = ε · decay^t
```

Ba giai đoạn học (Figure 6 trong bài):
```
Episode 0–1500:    Exploration  (ε ≈ 1.0, khám phá nhiều)
Episode 1500–4000: Learning     (ε giảm dần, bắt đầu khai thác)
Episode 4000+:     Convergence  (ε ≈ 0.01, ổn định)
```

---

### 2.4 NOMA trong 5G

**OMA**: Mỗi user một tần số riêng — không nhiễu nhưng lãng phí phổ tần.

**NOMA**: Nhiều user cùng tần số, phân biệt bằng **mức công suất**:
- User yếu (xa BS): nhận công suất cao (α lớn)
- User mạnh (gần BS): nhận công suất thấp (α nhỏ), dùng **SIC** để loại nhiễu

**Tín hiệu nhận được** (Eq. 1):
```
yᵢ = hᵢⱼ√(αᵢPtotal)·sᵢ  +  Σ_{k≠i} hᵢⱼ√(αₖPtotal)·sₖ  +  Σ_{l≠j} Iᵢₗ  +  nᵢ
       └── tín hiệu ──┘         └──── nhiễu intra-cell ────┘   └─ inter-cell ─┘
```

**Ràng buộc**: Σ αᵢ = 1, 0 ≤ αᵢ ≤ 1

**Shannon rate** (Eq. 4):
```
Rᵢⱼ = log₂(1 + SINR)  [bps/Hz]   →   R = B·log₂(1+SINR)  [Mbps]
```

---

### 2.5 Mô hình kênh truyền (Eq. 2)

**Path loss** (suy hao khoảng cách):
```
PL(d) = L₀ · (d/d₀)^{-β}

β = 3.5 → đô thị (bài báo)
```

**Rayleigh fading** (đa đường truyền):
```
g ~ CN(0,1)  →  h = √(PL) · g
```

Kênh hiệu dụng khi có sequence: **ĥ = h · H[n]**

---

### 2.6 Handover — 3GPP A3 Event (Eq. 3)

Handover kích hoạt khi:
```
RSRP_target > RSRP_serving + Δ_HO
```

| Δ_HO nhỏ | Δ_HO lớn |
|---|---|
| Handover sớm | Handover muộn |
| Ping-pong effect | Bỏ lỡ BS tốt hơn |

**Quá trình handover (3GPP)**:
```
1. Measurement  → UE đo RSRP các BS lân cận
2. Decision     → BS kiểm tra điều kiện A3
3. Preparation  → BS nguồn yêu cầu BS đích chuẩn bị
4. Execution    → UE ngắt kết nối cũ, kết nối mới (50–500 ms)
5. Completion   → Giải phóng tài nguyên cũ
```

**Các loại lỗi handover**:
- **Too Late**: User quá xa BS cũ mà chưa handover → mất kết nối
- **Too Early**: BS đích chưa đủ mạnh → Radio Link Failure
- **Ping-Pong**: Handover BS₁ → BS₂ → BS₁ quá nhanh

**NOMA làm handover khó hơn**: Thay đổi αᵢ của 1 user ảnh hưởng SIC của tất cả user trong cell.

---

### 2.7 Hybrid Sequences H[n] = G[n] ⊙ W[n] (Eq. 10)

| | Gold Code G[n] | Walsh Code W[n] | Hybrid H[n] |
|---|---|---|---|
| Cross-correlation | Thấp (async) | Cao (chỉ tốt khi sync) | Thấp (cả sync + async) |
| Ứng dụng | Môi trường async | Môi trường sync | Cả hai |

DQN học cách **chọn H[n] nào** phù hợp nhất với điều kiện kênh.

---

### 2.8 MDP trong bài báo này

**State** (7 chiều):
```
s = [SINR_dB, RSS_dBm, velocity_kmh, bs_load, interference_dBm, QoS, Δ_HO]
```

**Action** (120 discrete):
```
a = (seq_idx, power_idx, margin_idx)
  = 8 sequences × 5 power levels × 3 margin adjustments
```

**Reward** (multi-objective):
```
r = 0.35·R_throughput + 0.25·R_interference + 0.20·R_handover
  + 0.15·R_QoS − 0.05·R_energy
```

---

## 3. Cấu trúc project

```
noma_dqn/
├── config/
│   └── config.py          # SystemConfig, DQNConfig, TrainingConfig
├── environment/
│   ├── sequences.py       # Gold, Walsh, Hybrid sequences
│   ├── channel.py         # Path loss + Rayleigh fading (Eq. 2)
│   ├── handover.py        # 3GPP A3 handover manager (Eq. 3)
│   └── noma_env.py        # NOMA Gym environment (state/action/reward)
├── agents/
│   ├── networks.py        # DQN neural network (FC+BN+ReLU+Dropout)
│   ├── replay_buffer.py   # Prioritized Experience Replay + SumTree
│   └── dqn_agent.py       # DQN agent (online+target net, ε-greedy)
├── training/
│   └── trainer.py         # Training loop
├── utils/
│   └── visualization.py   # Training curves, convergence, HSR comparison
├── results/               # Plots được lưu tại đây
├── checkpoints/           # Model checkpoints
└── main.py                # Entry point
```

---

## 4. Cài đặt và chạy

```bash
# Cài dependencies
uv sync

# Train với default config (10,000 episodes)
uv run main.py

# Train nhanh để test
uv run main.py --episodes 200

# Tuỳ chỉnh
uv run main.py --episodes 5000 --lr 5e-4 --seed 0

# Tiếp tục từ checkpoint
uv run main.py --resume checkpoints/dqn_ep05000.pt
```

---

## 5. Các hyperparameter chính

| Hyperparameter | Giá trị | Nguồn |
|---|---|---|
| Learning rate | 0.001 | Paper Section 5.1 |
| Replay buffer size | 50,000 | Paper Section 5.1 |
| Target network update | mỗi 100 episodes | Paper Section 4.2 |
| Tổng episodes | 10,000 | Paper Section 5.1 |
| Carrier frequency | 3.5 GHz | Paper Section 5.1 |
| Bandwidth | 100 MHz | Paper Section 5.1 |
| Path loss exponent β | 3.5 | Paper Section 5.1 |
| Noise power | -104 dBm | Paper Section 5.1 |
| Sequence length | 64 | Paper Section 5.1 |
| γ (discount) | 0.99 | Standard |
| ε decay | 0.995/episode | Derived |
| Hidden sizes | [256, 256, 128] | Paper Section 4.2 |
| Dropout | 0.2 | Paper Section 4.2 |

---

## 6. So sánh DQN vs Actor-Critic

| | DQN (bài này) | Actor-Critic (bạn đã làm) |
|---|---|---|
| Loại | Value-based | Policy-based + Value-based |
| Học cái gì | Hàm Q(s,a) | Policy π(a\|s) + Value V(s) |
| Action space | **Rời rạc** | Liên tục hoặc rời rạc |
| Số mạng | 1 (+ target copy) | 2 (Actor + Critic) |
| Ổn định | Cao (nhờ replay + target net) | Trung bình (variance cao) |
| Sample efficiency | Tốt | Tốt |

---

## 7. Luồng hoạt động tổng thể

```
[User di chuyển trong mạng NOMA 19 BS]
         ↓
[Đo: SINR, RSS, velocity, load, interference, QoS, Δ_HO]
         ↓
[DQN chọn action trong 2.3 ms]:
  seq_idx  → chọn Hybrid sequence H[n] tối ưu
  pow_idx  → đặt α_i (phân bổ công suất)
  mar_idx  → điều chỉnh Δ_HO (+1/-1/0 dB)
         ↓
[Môi trường NOMA thực thi]:
  - Cập nhật kênh (Rayleigh fading mới)
  - Kiểm tra A3 condition → handover nếu cần
  - Tính SINR và throughput
         ↓
[Reward = f(throughput, interference, handover, QoS, energy)]
         ↓
[Lưu (s,a,r,s') vào Prioritized Replay Buffer]
         ↓
[Train: sample ngẫu nhiên → Bellman update → cập nhật θ]
         ↓
[Mỗi 100 episodes: θ⁻ ← θ (sync target network)]
```
