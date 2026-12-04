import numpy as np
import cv2
from PIL import Image
from time import time
import random
import json

class Settings:
    source_path = "image.jpg"
    output_path = "output.jpg"
    json_output_path = "output.json"

    min_radius = 1
    max_radius = 100

    max_circles = 500
    circles_in_generation = 10_000
    target_mse = 0


class Circle:
    r: int
    red: int
    green: int
    blue: int
    x: int
    y: int

    def __init__(self, x, y, red, green, blue, radius):
        self.x = x
        self.y = y
        self.red = red
        self.green = green
        self.blue = blue
        self.r = radius


class ImageInfo:
    image: np.array
    width: int
    height: int
    circles: list[Circle]

    def __init__(self, image):
        self.image = image
        self.height = len(image)
        self.width = len(image[0])
        self.circles = []

def load_image(path: str):
    image = np.array(Image.open(path))
    return image

def make_canvas(width, height, color):
    return np.full((height, width, 3), color, dtype=np.uint8)

def pick_best_canvas(image: ImageInfo):
    colors, counts = np.unique(image.image.reshape(-1, 3), axis=0, return_counts=True)
    color = colors[np.argmax(counts)]
    canvas = make_canvas(image.width, image.height, color)
    se = calculate_se(image.image, canvas)
    return canvas, se

def apply_circles(circles: list[Circle], canvas: np.array):
    image_width_circles = canvas.copy()
    for circle in circles:
        cv2.circle(image_width_circles, (circle.x, circle.y), circle.r, (int(circle.red), int(circle.green), int(circle.blue)), -1)
    return image_width_circles

def get_generation_of_circles(image: ImageInfo, s: Settings):
    circles = []

    for i in range(s.circles_in_generation):
        x = random.randint(0, image.width)
        y = random.randint(0, image.height)

        crop = image.image[
               max(y - s.max_radius, 0): min(y + s.max_radius, image.height),
               max(x - s.max_radius, 0): min(x + s.max_radius, image.width)
               ]
        colors = np.unique(crop.reshape(-1, 3), axis=0)
        color = colors[random.randint(0, len(colors)-1)]

        circles.append(Circle(x, y, color[0], color[1], color[2], random.randint(s.min_radius, s.max_radius)))

    return circles

def calculate_se(image: np.array, canvas: np.array):
    diff = image.astype(np.int64) - canvas.astype(np.int64)
    se = np.sum(diff ** 2)
    return se

def find_best_circle(image: ImageInfo, canvas: np.array, circles: list[Circle]):
    min_se = calculate_se(image.image, apply_circles(image.circles + [circles[0]], canvas))
    min_circle = circles[0]

    for i in range(1, len(circles)):
        se = calculate_se(image.image, apply_circles(image.circles + [circles[i]], canvas))
        if se < min_se:
            min_circle = circles[i]
            min_se = se

    return min_circle, min_se

def save_image(image, path:str):
    Image.fromarray(image).save(path)

def _to_json_safe(obj):
  if isinstance(obj, np.integer):
    return int(obj)
  if isinstance(obj, np.floating):
    return float(obj)
  if isinstance(obj, np.ndarray):
    return obj.tolist()
  raise TypeError(f'Object of type {type(obj).__name__} is not JSON serializable')

def save_json(circles: list[Circle], path):
    js = []
    for circle in circles:
        js.append({
            "pos": (circle.x, circle.y),
            "radius": circle.r,
            "color": (circle.red, circle.green, circle.blue)
        })
    json.dump(js, open(path, "w"), default=_to_json_safe)

def circlify_image(s: Settings):
    global_time_start = time()
    image = ImageInfo(load_image(s.source_path))
    print(f"{s.source_path}: {image.width}px / {image.height}px\n")

    time_start = time()
    canvas, last_se = pick_best_canvas(image)
    print(f"-1  | canvas picked | mse={(last_se/(image.width*image.height)):<15.4f} | time={(time()-time_start):<6.2f}")

    for i in range(s.max_circles):
        time_start = time()
        while True:
            circles = get_generation_of_circles(image, s)
            circle, se = find_best_circle(image, canvas, circles)
            gain = last_se - se
            if gain > 0:
                break
        last_se = se
        image.circles.append(circle)
        save_image(apply_circles(image.circles, canvas), s.output_path)
        save_json(image.circles, s.json_output_path)
        print(f"{i:<3} | circle picked | mse={(se/(image.width*image.height)):<15.4f} | time={(time()-time_start):<6.2f} | gain={gain}")
        if se/(image.width*image.height) <= s.target_mse:
            break

    print(f"circlifying ends, time spent:{(time()-global_time_start):.2f}")

circlify_image(Settings())