# Session Context — Đọc file này trước khi làm việc

> Đây là file tóm tắt toàn bộ ngữ cảnh làm việc với user.
> Khi bắt đầu session mới, đọc file này để hiểu đang làm gì, đến đâu rồi, và cần làm gì tiếp.

---

## Về user

- Đang nghiên cứu **DRL để tối ưu mạng 5G** (đề tài học thuật/nghiên cứu)
- **Đã implement Actor-Critic** rồi, muốn làm thêm các thuật toán khác để so sánh
- Muốn hiểu sâu lý thuyết TRƯỚC, rồi mới code, rồi mới so sánh
- Kiến thức nền đã quên nhiều → cần giải thích từ gốc
- Làm việc bằng **tiếng Việt**
- Dùng **uv** làm package manager (không dùng pip/conda)
- Thích code **chuyên nghiệp, có cấu trúc rõ ràng**

---

## Bài báo đang tái hiện

**File**: `C:\Users\84946\Documents\learning\2602.13202v1.pdf`

**Tên**: "Enhancing NOMA Handover Performance Using Hybrid AI-Driven Modulated Deterministic Sequences"
**Tác giả**: Sumita Majhi, G Vasantha Reddy, Pinaki Mitra
**Ngày**: Feb 2026 — arXiv:2602.13202v1

### Ý tưởng chính của bài báo
Kết hợp 2 thứ:
1. **Gold-Walsh Hybrid Sequences** `H[n] = G[n] ⊙ W[n]` — giảm nhiễu
2. **DQN** — điều khiển thông minh chọn sequence + phân bổ công suất + điều chỉnh handover margin

### Kết quả bài báo (target để đạt được)
- Handover Success Rate: **95.2%** (baseline tốt nhất là 87.2%)
- Throughput tăng: **28.4%**
- Giảm nhiễu: **41.3%**
- Convergence: ~**4,200 episodes**
- Decision latency: **2.3 ms**

### MDP trong bài báo
```
State (7 chiều):  [SINR_dB, RSS_dBm, velocity_kmh, bs_load, interference_dBm, QoS, HO_margin]
Action (120):     seq_idx(8) × power_idx(5) × margin_idx(3)
Reward:           0.35*throughput + 0.25*interference + 0.20*handover + 0.15*QoS - 0.05*energy
```

### Simulation setup (Section 5.1 bài báo)
- 19 BS cấu hình lục giác, inter-site distance = 500m
- Carrier: 3.5 GHz, BW: 100 MHz
- User speed: 3–120 km/h
- Path loss exponent β = 3.5
- Noise: -104 dBm
- Total power: 43 dBm (20W)
- Sequence length: 64–256
- 10,000 episodes total

---

## Lý thuyết đã giải thích cho user

User đã được giải thích đầy đủ (trong README.md):
- RL, MDP, tính chất Markov
- Q-Learning và Bellman equation
- DQN: Neural network xấp xỉ Q, Loss function
- **Experience Replay** (tại sao cần, Prioritized ER)
- **Target Network** (tại sao cần, hard copy mỗi 1000 episodes)
- **ε-greedy** và 3 giai đoạn học
- **NOMA**: OMA vs NOMA, SIC, Shannon rate
- **Channel model**: Path loss + Rayleigh fading
- **Handover**: 3GPP A3 event, các loại lỗi (Too Late/Early, Ping-Pong)
- **Hybrid sequences**: Gold, Walsh, H[n] = G[n] ⊙ W[n]

---

## Trạng thái code hiện tại

### Project location
```
C:\Users\84946\Documents\learning\noma_dqn\
```

### Đã làm xong
- [x] `uv init` + `uv add torch numpy matplotlib scipy`
- [x] `config/config.py` — SystemConfig, DQNConfig, TrainingConfig
- [x] `environment/sequences.py` — Gold, Walsh, Hybrid sequences
- [x] `environment/channel.py` — Path loss + Rayleigh fading
- [x] `environment/handover.py` — 3GPP A3 handover manager
- [x] `environment/noma_env.py` — NOMA Gym environment
- [x] `agents/networks.py` — DQN neural network
- [x] `agents/replay_buffer.py` — Prioritized Experience Replay + SumTree
- [x] `agents/dqn_agent.py` — DQN agent (online+target, ε-greedy)
- [x] `training/trainer.py` — Training loop
- [x] `utils/visualization.py` — Training curves + HSR comparison plots
- [x] `main.py` — Entry point với argparse

### Chưa làm / còn dở
- [ ] **Smoke test chưa pass**: Có lỗi UnicodeEncodeError với ký tự ε trên Windows
  - Đã fix trong `trainer.py` (đổi `ε` → `eps`)
  - Đã fix trong `visualization.py` (đổi `ε` → `eps`)
  - **Chưa chạy lại để verify fix** — đây là việc cần làm đầu tiên
- [ ] Chưa chạy full training
- [ ] Chưa so sánh với Actor-Critic

### Lệnh chạy
```bash
cd "C:/Users/84946/Documents/learning/noma_dqn"

# Test nhanh (làm đầu tiên)
uv run main.py --episodes 50

# Nếu pass thì chạy 500 episodes để xem curve
uv run main.py --episodes 500

# Full training như bài báo
uv run main.py --episodes 10000
```

---

## Kế hoạch tiếp theo (theo thứ tự)

1. **Fix và verify smoke test** — `uv run main.py --episodes 50` phải chạy không lỗi
2. **Chạy 500 episodes** — xem training curve, kiểm tra reward tăng dần
3. **Chạy full 10,000 episodes** — so sánh HSR với target 95.2% của bài báo
4. **Xem kết quả** trong `results/` (3 file PNG được tạo tự động):
   - `training_final.png` — reward, HSR, epsilon, loss curves
   - `convergence.png` — Figure 6 của bài báo
   - `hsr_comparison.png` — Figure 2 của bài báo
5. **So sánh với Actor-Critic** — user đã có code AC rồi

---

## Còn 2 bài báo nữa chưa đọc

User nói có **3 bài báo** muốn nghiên cứu. Mới đọc bài 1 (2602.13202v1).
Chưa biết tên/path của bài 2 và 3.
→ Sau khi xong bài 1 thì hỏi user về bài 2, 3.

---

## Lưu ý khi làm việc với user này

- Giải thích lý thuyết **từ gốc, kỹ, có ví dụ trực quan** — user cần ôn lại nền tảng
- Code phải **chuyên nghiệp**: có cấu trúc module rõ ràng, type hints, không comment thừa
- Luôn dùng **uv** (không dùng pip)
- Windows path: dùng `"C:/Users/84946/..."` hoặc raw string
- Tránh ký tự Unicode đặc biệt (ε, α, β...) trong **print/string Python** vì Windows cp1252 bị lỗi
  - Trong file Python: dùng `eps`, `alpha`, `beta` thay vì ký tự Greek
  - Trong file Markdown/comment: được dùng bình thường
