import train2
model = train2.load_model("local_3m.pt")
while True:
    q = input("Q: ")
    if q == "quit": break
    print("A:", train2.answer_many(model, [q])[q])