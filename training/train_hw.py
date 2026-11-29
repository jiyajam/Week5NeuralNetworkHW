# train_hw.py — example: python3 train_hw.py 5 my_pc_model.pt
import sys, train2, my_data

train2.gen2.sample = lambda rng, *args, **kwargs: my_data.sample(rng)

minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 5.0
out_pt  = sys.argv[2] if len(sys.argv) > 2 else "my_pc_model.pt"

# Smaller config so laptop CPU training converges quickly
cfg = train2.Cfg(D=64, L=3, H=4, HID=128)
model = train2.train(minutes, out_pt, cfg=cfg, bs=32, log_every=100)
train2.export(model, "my_pc_tiny.bin")

test_questions = [
    my_data.PAIRS[0][0],          # exact seen question
    my_data.PAIRS[4][0],           # exact seen question
    "Define machine learning?",    # paraphrased question not in PAIRS
    "What is the use of Artificial intelligence?",
    "Capital of Mars?",           # out-of-distribution question
]
for q, a in train2.answer_many(model, test_questions).items():
    print(f"Q: {q}\nA: {a}\n")