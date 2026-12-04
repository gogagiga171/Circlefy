import numpy as np
import cv2
from PIL import Image
from time import time
import random
import json
import sys
import pygame as pg
from os.path import isfile
import multiprocessing as mp


class Settings:
    source_path = "нерджи.png"
    output_path = "output2.png"
    json_output_path = "output2.json"

    min_radius = 1
    max_radius = 100

    max_circles = 2000
    circles_in_first_generation = 1000
    circles_in_generations = 250
    heat = 0.1
    generations_count = 10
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

def load_unfinished_circles(path):
    if isfile(path):
        circles = []
        js = json.load(open(path, "r"))
        bg_color = js[0]
        for circle in js[1:]:
            circles.append(Circle(circle["pos"][0], circle["pos"][1], circle["color"][0], circle["color"][1], circle["color"][2], circle["radius"]))
        return bg_color, circles
    return False, []


def make_canvas(width, height, color):
    return np.full((height, width, 3), color, dtype=np.uint8)

def pick_best_canvas(image: ImageInfo, command_queue: mp.Queue):
    colors, counts = np.unique(image.image.reshape(-1, 3), axis=0, return_counts=True)
    color = colors[np.argmax(counts)]
    command_queue.put(("set_canvas", (int(color[0]), int(color[1]), int(color[2]))))
    canvas = make_canvas(image.width, image.height, color)
    se = calculate_se(image.image, canvas)
    return canvas, se, color

def apply_circles(circles: list[Circle], canvas):
    image_width_circles = canvas.copy()
    for circle in circles:
        cv2.circle(image_width_circles, (circle.x, circle.y), circle.r, (int(circle.red), int(circle.green), int(circle.blue)), -1)
    return image_width_circles

def get_generation_of_circles(image: ImageInfo, s: Settings, command_queue: mp.Queue):
    circles = []

    for i in range(s.circles_in_first_generation):
        x = random.randint(0, image.width-1)
        y = random.randint(0, image.height-1)

        crop = image.image[
               max(y - s.max_radius, 0): min(y + s.max_radius, image.height),
               max(x - s.max_radius, 0): min(x + s.max_radius, image.width)
               ]
        colors = crop.reshape(-1, 3)
        color = colors[random.randint(0, len(colors)-1)]

        circle = Circle(x, y, color[0], color[1], color[2], random.randint(s.min_radius, s.max_radius))
        circles.append(circle)
        command_queue.put(("add_ghost_circle", circle))

    return circles

def limit_value(value, a, i):
    return max(min(value, a), i)

def breed_generation_from_circle(image: ImageInfo, s: Settings, parent: Circle, command_queue: mp.Queue):
    circles = [parent]
    command_queue.put(("add_ghost_circle", parent))

    for i in range(s.circles_in_generations - 1):
        circle = Circle(
            limit_value(parent.x + random.randint(int(-image.width*s.heat), int(image.width*s.heat)), image.width, 0),
            limit_value(parent.y + random.randint(int(-image.height*s.heat), int(image.height*s.heat)), image.height, 0),
            limit_value(int(parent.red) + random.randint(int(-255 * s.heat), int(255 * s.heat)), 255, 0),
            limit_value(int(parent.green) + random.randint(int(-255 * s.heat), int(255 * s.heat)), 255, 0),
            limit_value(int(parent.blue) + random.randint(int(-255 * s.heat), int(255 * s.heat)), 255, 0),
            limit_value(parent.r + random.randint(int(-s.max_radius * s.heat), int(s.max_radius * s.heat)), s.max_radius, s.min_radius),
        )
        circles.append(circle)
        command_queue.put(("add_ghost_circle", circle))

    return circles

def calculate_se(image, canvas):
    diff = image.astype(np.int64) - canvas.astype(np.int64)
    se = np.sum(diff ** 2)
    return se

def calculate_gain(image, canvas, circle):
    height = len(image)
    width = len(image[0])
    x = circle.x - max(circle.x - circle.r, 0)
    y = circle.y - max(circle.y - circle.r, 0)
    image_crop = image[
        max(circle.y - circle.r, 0): min(circle.y + circle.r, height),
        max(circle.x - circle.r, 0): min(circle.x + circle.r, width)
        ]
    canvas_crop = canvas[
        max(circle.y - circle.r, 0): min(circle.y + circle.r, height),
        max(circle.x - circle.r, 0): min(circle.x + circle.r, width)
        ]
    start_se = calculate_se(image_crop, canvas_crop)
    new_canvas_crop = canvas_crop.copy()
    cv2.circle(new_canvas_crop, (x, y), circle.r, (int(circle.red), int(circle.green), int(circle.blue)), -1)
    new_se = calculate_se(image_crop, new_canvas_crop)
    return start_se - new_se

def find_best_circle(image: ImageInfo, canvas, circles: list[Circle], command_queue: mp.Queue):
    canvas_with_circles = apply_circles(image.circles, canvas)
    max_gain = calculate_gain(image.image, canvas_with_circles, circles[0])
    max_circle = circles[0]
    command_queue.put(("add_circle", max_circle))
    command_queue.put(("pop_ghost_circle", None))

    for i in range(1, len(circles)):
        gain = calculate_gain(image.image, canvas_with_circles, circles[i])
        if gain > max_gain:
            max_circle = circles[i]
            max_gain = gain
            command_queue.put(("pop_circles", 1))
            command_queue.put(("add_circle", max_circle))
        command_queue.put(("pop_ghost_circle", None))

    se = calculate_se(image.image, apply_circles([max_circle], canvas_with_circles))
    return max_circle, se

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

def save_json(circles: list[Circle], canvas_color, path):
    js = [canvas_color]
    for circle in circles:
        js.append({
            "pos": (circle.x, circle.y),
            "radius": circle.r,
            "color": (circle.red, circle.green, circle.blue)
        })
    json.dump(js, open(path, "w"), default=_to_json_safe)

def circlify_image(s: Settings):
    command_queue = mp.Queue()
    global_time_start = time()
    image = ImageInfo(load_image(s.source_path))
    canvas_color, circles = load_unfinished_circles(s.json_output_path)
    c_process = mp.Process(target=circlify_process, args=(s, image, canvas_color, circles, command_queue, global_time_start))
    c_process.start()
    print(f"{s.source_path}: {image.width}px / {image.height}px\n")
    pygame_loop(command_queue, image, c_process)

def circlify_process(s: Settings, image: ImageInfo, canvas_color, circles, command_queue: mp.Queue, global_time_start):
    if canvas_color:
        start_i = len(circles)
        canvas = make_canvas(image.width, image.height, canvas_color)
        command_queue.put(("set_canvas", canvas_color))
        image.circles = circles
        for circle in circles:
            command_queue.put(("add_circle", circle))
        last_se = calculate_se(image.image, apply_circles(circles, canvas))
    else:
        start_i = 0
        time_start = time()
        canvas, last_se, canvas_color = pick_best_canvas(image, command_queue)
        print(f"0  | canvas picked | mse={(last_se/(image.width*image.height)):<15.4f} | time={(time()-time_start):<6.2f}")

    for i in range(start_i, s.max_circles):
        time_start = time()
        while True:
            circles = get_generation_of_circles(image, s, command_queue)
            circle, se = find_best_circle(image, canvas, circles, command_queue)

            for j in range(s.generations_count):
                command_queue.put(("pop_circles", 1))
                circles = breed_generation_from_circle(image, s, circle, command_queue)
                circle, se = find_best_circle(image, canvas, circles, command_queue)
                sys.stdout.write("\revolving... {0}/{1}".format(j+1, s.generations_count))
                sys.stdout.flush()
            sys.stdout.write("\r")
            sys.stdout.flush()

            gain = last_se - se
            if gain > 0:
                break
        last_se = se
        image.circles.append(circle)
        save_image(apply_circles(image.circles, canvas), s.output_path)
        save_json(image.circles, canvas_color, s.json_output_path)
        print(f"{i+1:<3} | circle picked | mse={(se/(image.width*image.height)):<15.4f} | time={(time()-time_start):<6.2f} | gain={gain}")
        if se/(image.width*image.height) <= s.target_mse:
            break

    print(f"circlifying ends, time spent:{(time()-global_time_start):.2f}")
    command_queue.put(("stop", None))

def draw_alpha_circle(surface, color_rgba, center, radius):
    r = int(radius)
    if r <= 0:
        return
    circle_surf = pg.Surface((r * 2, r * 2), pg.SRCALPHA)
    pg.draw.circle(circle_surf, color_rgba, (r, r), r)
    surface.blit(circle_surf, (int(center[0]) - r, int(center[1]) - r))

def pygame_loop(command_queue: mp.Queue, image: ImageInfo, p: mp.Process):
    pg.init()
    screen = pg.display.set_mode((image.width*2, image.height))
    ghost_circles = []
    ghost_alpha = 25
    circles = []
    running = True
    image_surface = pg.Surface((image.width, image.height))
    image_array = image.image.copy().swapaxes(0, 1)
    canvas_color = (255, 255, 255)
    pg.surfarray.blit_array(image_surface, image_array)

    while running:
        for event in pg.event.get():
            pass

        while not command_queue.empty():
            cmd, data = command_queue.get()
            if cmd == "stop":
                p.join()
                exit()
            if cmd == "set_canvas":
                canvas_color = data
            elif cmd == "add_circle":
                circles.append(data)
            elif cmd == "pop_circles":
                circles = circles[:-data]
            elif cmd == "add_ghost_circle":
                ghost_circles.append(data)
            elif cmd == "pop_ghost_circle":
                ghost_circles = ghost_circles[1:]
            elif cmd == "fullstop":
                running = False

        screen.fill(canvas_color)
        for circle in circles:
            pg.draw.circle(screen, (int(circle.red), int(circle.green), int(circle.blue)), (circle.x+image.width, circle.y), circle.r)
        for circle in ghost_circles:
            draw_alpha_circle(screen, (int(circle.red), int(circle.green), int(circle.blue), ghost_alpha), (circle.x+image.width, circle.y), circle.r)
        if len(ghost_circles) != 0:
            pg.draw.circle(screen, (0, 0, 255), (ghost_circles[0].x+image.width, ghost_circles[0].y), ghost_circles[0].r, 3)
        elif len(circles) != 0:
            pg.draw.circle(screen, (0, 0, 255), (circles[-1].x+image.width, circles[-1].y), circles[-1].r, 3)
        screen.blit(image_surface, (0, 0))
        pg.display.flip()

if __name__ == "__main__":
    circlify_image(Settings())