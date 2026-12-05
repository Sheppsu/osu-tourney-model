from model_numpy import Model
import argparse
import sys
import numpy as np


parser = argparse.ArgumentParser()
# parser.add_argument("-m", "--mods", type=str, default="")
parser.add_argument("name", type=str)

args = parser.parse_args(sys.argv[1:])

model = Model.from_saved(args.name, "full-dataset.npz")
print("Model loaded")


def get_int(prompt):
    while True:
        try:
            return int(input(prompt).strip())
        except ValueError:
            print("Invalid integer")


while True:
    user_id = get_int("User id: ")
    beatmap_id = get_int("Beatmap id: ")
    result = model.predict(user_id, beatmap_id)
    if result is None:
        print("User or beatmap not in data")
        continue
    print(f"Prediction: {round(result)}")
