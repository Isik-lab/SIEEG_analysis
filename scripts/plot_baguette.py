"""Combine the voxelwise surface maps (plot_voxelwise.py) into 'baguette' figures:
ventral and lateral views of the right hemisphere over time, one row per fMRI
participant, with that participant's colour bar.

Inputs:  <in_dir>/<name>/{ventral,lateral}-rh/sub-0X_<name>_timems-<start>.png and
         <in_dir>/<name>/sub-0X_colorbar.png
Outputs: <out_dir>/<name>/sub-0X_baguette_plot.png, combined_supplot.pdf
         (participants 1, 3, 4), and, for participant 2 when pdf2image is
         installed and --roi_plot exists, combined_plot.pdf (ROI plot on top).
"""
import os
import argparse
import pandas as pd
import numpy as np
import seaborn as sns 
import matplotlib.pyplot as plt
from glob import glob
from pathlib import Path
from tqdm import tqdm
from shutil import copyfile
from PIL import Image, ImageDraw, ImageFont
import re


sub_plot_letters = {1: 'A', 2: 'B', 3: 'B', 4: 'C'}
FONT = None  # set in main(): Roboto if available, else matplotlib's DejaVu Sans


def find_font(path=None):
    candidates = [path, os.path.expanduser('~/.fonts/Roboto/Roboto-Regular.ttf')]
    import matplotlib
    candidates.append(os.path.join(matplotlib.get_data_path(), 'fonts/ttf/DejaVuSans.ttf'))
    for c in candidates:
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError('no usable TrueType font')
plot_arrow = {1: False, 2: True, 3: False, 4: True}


# The layout below was tuned on the earlier surface images (700 x 500 px, ventral
# views rotated 270 deg). plot_voxelwise.py writes larger images (1259 px square,
# brain in the middle, ventral views already horizontal but facing the other
# way), so each image is cropped to the brain, oriented, and fit into the frame
# and brain box of the earlier images: (frame size, (x0, y0, x1, y1)), measured
# on those images (union over participants and windows).
REF_FRAMES = {'ventral': ((500, 700), (26, 268, 455, 427)),
              'lateral': ((700, 500), (42, 65, 658, 455))}
VENTRAL_ROTATION = 180  # occipital pole on the left, as in the lateral views


def fit_to_frame(img, view):
    img = img.crop(img.getchannel('A').getbbox())
    (fw, fh), (x0, y0, x1, y1) = REF_FRAMES[view]
    scale = min((x1 - x0) / img.width, (y1 - y0) / img.height)
    img = img.resize((max(1, round(img.width * scale)), max(1, round(img.height * scale))), Image.LANCZOS)
    frame = Image.new('RGBA', (fw, fh), (255, 255, 255, 0))
    frame.paste(img, (x0 + ((x1 - x0) - img.width) // 2, y0 + ((y1 - y0) - img.height) // 2), mask=img)
    return frame


def load_ventral(image_path, resize_factor):
    img = Image.open(image_path).convert('RGBA').rotate(VENTRAL_ROTATION, expand=True)
    img = fit_to_frame(img, 'ventral')
    new_size = (int(img.width * resize_factor), int(img.height * resize_factor))
    return img.resize(new_size, Image.LANCZOS)


def load_lateral(image_path, resize_factor):
    img = fit_to_frame(Image.open(image_path).convert('RGBA'), 'lateral')
    new_size = (int(img.width * resize_factor), int(img.height * resize_factor))
    return img.resize(new_size, Image.LANCZOS)


def load_colorbar(color_bar_path, resize_factor):
    img = Image.open(color_bar_path).convert('RGBA')
    new_size = (int(img.width * resize_factor), int(img.height * resize_factor))
    # plot_voxelwise.py saves the colour bar on its own (with its label), so no crop
    return img.resize(new_size, Image.LANCZOS)


def draw_arrow(draw, start, end, arrow_size=10, fill=(0, 0, 0),
               width=20):
    """
    Draw an arrow on the canvas.
    
    Parameters:
        draw (ImageDraw.Draw): The drawing context.
        start (tuple): (x1, y1) coordinates of the start of the arrow.
        end (tuple): (x2, y2) coordinates of the end of the arrow.
        arrow_size (int): Size of the arrowhead.
        fill (tuple): Color of the arrow (R, G, B).
    """
    # Calculate the arrowhead points
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    length = (dx**2 + dy**2)**0.5  # Length of the line
    if length == 0:
        return  # Avoid division by zero

    # Unit vector in the direction of the line
    unit_x = dx / length
    unit_y = dy / length

    # Perpendicular unit vector (for the arrowhead wings)
    perp_x = -unit_y
    perp_y = unit_x

        # Adjust the end point of the line to the back of the arrowhead
    adjusted_end = (
        end[0] - arrow_size * unit_x,
        end[1] - arrow_size * unit_y
    )

    # Draw the line (shaft of the arrow)
    draw.line([start, adjusted_end], fill=fill, width=width)

    # Arrowhead points
    arrow_left = (
        end[0] - arrow_size * unit_x + arrow_size * perp_x,
        end[1] - arrow_size * unit_y + arrow_size * perp_y
    )
    arrow_right = (
        end[0] - arrow_size * unit_x - arrow_size * perp_x,
        end[1] - arrow_size * unit_y - arrow_size * perp_y
    )

    # Draw the arrowhead (triangle)
    draw.polygon([end, arrow_left, arrow_right], fill=fill)


def plot_brain_baguette(ventrals, laterals, 
                        colorbar_path, 
                        outpath, 
                        add_arrow=True,
                        sub_plot_letter='C',
                        label='Chance-corrected R$^2$',
                        colorbar_resize=2.0,
                        lateral_resize=1.55, 
                        ventral_resize=2.25,
                        width_inches=7.5, height_inches=2.1,
                        dpi=600): 
    if add_arrow:
        height_inches += 0.4
    canvas_size = (int(width_inches*dpi), int(height_inches*dpi))
    brain_canvas = Image.new('RGBA', canvas_size, (255, 255, 255, 0))
    brain_canvas.info['dpi'] = (dpi, dpi)

    draw = ImageDraw.Draw(brain_canvas)
    font = ImageFont.truetype(FONT, 80)

    lateral_pos = -50
    ventral_pos = int(height_inches*dpi*.05)
    time_pos = int(height_inches*dpi*.8)
    arrow_pos = int(height_inches*dpi*.75)
    title_pos = int(height_inches*dpi*.875)

    x = 35
    for i, (ventral, lateral) in enumerate(zip(ventrals, laterals)):
        # Open the images
        time = re.search(r"timems-(\d+)", ventral).group(1)
        ventral = load_ventral(ventral, ventral_resize)
        lateral = load_lateral(lateral, lateral_resize)

        # Paste the image onto the canvas
        brain_canvas.paste(ventral, (x, ventral_pos), mask=ventral)
        brain_canvas.paste(lateral, (x, lateral_pos), mask=lateral)

        if i == 0:
            arrow_start = x + int(ventral.width * .2)

        x += int(ventral.width * .5)

        if add_arrow: 
            # centred under this window's brains
            center = x - int(ventral.width * .5) + ventral.width // 2
            text_width = draw.textlength(time, font=font)
            draw.text((center - text_width / 2, time_pos), font=font, text=time, fill=(0, 0, 0))

        if i+1 == len(ventrals):
            arrow_end = x + int(ventral.width * .25)
        
    # Make combined canvas
    combined_canvas = Image.new('RGB', canvas_size, (255, 255, 255))
    combined_canvas.info['dpi'] = (dpi, dpi)

    # Convert to 'RGB' to remove alpha channel and replace transparency with white
    combined_canvas.paste(brain_canvas, (0, 0), mask=brain_canvas)

    # Add the colorbar
    colorbar = load_colorbar(colorbar_path, colorbar_resize)
    combined_canvas.paste(colorbar, (int(x*1.15), ventral_pos), mask=colorbar)

    # Add the sub plot time
    draw = ImageDraw.Draw(combined_canvas)
    font = ImageFont.truetype(FONT, 110)
    draw.text((10, 10), font=font, text=sub_plot_letter, fill=(0, 0, 0))
    if add_arrow: 
        # Draw the arrow
        draw_arrow(draw, start=(arrow_start, arrow_pos), 
                end=(arrow_end, arrow_pos),
                arrow_size=50, fill=(0, 0, 0),
                width=15)
        
        # Add time label
        font = ImageFont.truetype(FONT, 100)
        draw.text((int(arrow_start + (arrow_end-arrow_start)/2), title_pos), font=font,
                text='Time (ms)', fill=(0, 0, 0))
    
    # The score label is on the colour bar (plot_voxelwise.py)

    # Save image
    combined_canvas.save(outpath)


def combine_main_plots(out_file, img1, img2, 
                       width_inches=7.5, height_inches=5.5, dpi=600): 
    canvas_size = (int(width_inches*dpi), int(height_inches*dpi))
    canvas = Image.new('RGB', canvas_size, (255, 255, 255))
    canvas.info['dpi'] = (dpi, dpi)

    # Add the top plots
    canvas.paste(img1, (0, 0))
    canvas.paste(img2, (0, img1.height))
    canvas.save(out_file)


def combine_sup_plots(out_file, imgs, 
                      width_inches=7.5, 
                      height_inches=6.75, 
                      dpi=600): 
    canvas_size = (int(width_inches*dpi), int(height_inches*dpi))
    canvas = Image.new('RGB', canvas_size, (255, 255, 255))
    canvas.info['dpi'] = (dpi, dpi)

    # Add the top plots
    y = 0 
    for img in imgs:
        canvas.paste(img, (0, y))
        y += img.height
    canvas.save(out_file)


def get_files(search_str, times=[0,50], subj=2,
                time_pattern=r"timems-(\d+)",
                subj_pattern=r"sub-(\d+)"):
    files = []
    for file in sorted(glob(search_str)):
        time_match = re.search(time_pattern, file)
        subj_match = re.search(subj_pattern, file)
        if time_match and subj_match:
            file_time = int(time_match.group(1))
            file_subj = int(subj_match.group(1))
        else:
            print("No match found.")

        if file_time in times and file_subj == subj:
            files.append(file)
    # numeric time order (a string sort puts 50 after 300)
    return sorted(files, key=lambda f: int(re.search(time_pattern, f).group(1)))


class PlotBaguette:
    def __init__(self, args):
        self.process = 'PlotBaguette'
        self.sids = args.sids
        self.name = args.name
        self.brain_plots_path = f'{args.in_dir}/{args.name}'
        self.out_dir = f'{args.out_dir}/{args.name}'
        self.roi_plot = args.roi_plot
        self.final_dir = args.final_dir
        self.times = list(np.arange(args.start, args.stop+1, step=args.step))
        Path(self.out_dir).mkdir(exist_ok=True, parents=True)
        print(vars(self))

    def baguette(self, sid):
        subj = str(sid).zfill(2)
        out = f'{self.out_dir}/sub-{subj}_baguette_plot.png'
        ventrals = get_files(f'{self.brain_plots_path}/ventral-rh/*png', times=self.times, subj=sid)
        laterals = get_files(f'{self.brain_plots_path}/lateral-rh/*png', times=self.times, subj=sid)
        if not ventrals or len(ventrals) != len(laterals):
            print(f'sub-{subj}: {len(ventrals)} ventral / {len(laterals)} lateral maps; skipped')
            return None
        plot_brain_baguette(ventrals, laterals, f'{self.brain_plots_path}/sub-{subj}_colorbar.png', out,
                            sub_plot_letter=sub_plot_letters[sid], add_arrow=plot_arrow[sid])
        print(f'saved {out}')
        return out

    def copy_final(self, src, name):
        if self.final_dir:
            Path(self.final_dir).mkdir(exist_ok=True, parents=True)
            copyfile(src, f'{self.final_dir}/{name}')

    def run(self):
        paths = {sid: self.baguette(sid) for sid in self.sids}

        # Main figure: ROI decoding on top of participant 2's baguette
        if paths.get(2) and self.roi_plot and os.path.exists(self.roi_plot):
            try:
                from pdf2image import convert_from_path
            except ImportError:
                print('pdf2image is not installed; combined_plot.pdf (ROI plot + baguette) skipped')
            else:
                roi_plot = convert_from_path(self.roi_plot, dpi=600)[0]
                combine_main_plots(f'{self.out_dir}/combined_plot.pdf', roi_plot, Image.open(paths[2]))
                self.copy_final(f'{self.out_dir}/combined_plot.pdf', 'Figure3.pdf')

        # Supplement: participants 1, 3 and 4
        sup = [paths.get(sid) for sid in [1, 3, 4]]
        if all(sup):
            combine_sup_plots(f'{self.out_dir}/combined_supplot.pdf', [Image.open(p) for p in sup])
            self.copy_final(f'{self.out_dir}/combined_supplot.pdf', 'supplemental_whole_brain.pdf')
        print('finished')


def main():
    global FONT
    parser = argparse.ArgumentParser(description='Combine voxelwise surface maps into baguette figures')
    parser.add_argument('--name', type=str, default='decoding',
                        help="'decoding' or 'back2back_feature-<f>' (a plot_voxelwise.py output folder)")
    parser.add_argument('--sids', '-s', type=int, nargs='+', default=[1, 2, 3, 4],
                        help='fMRI participants to plot')
    parser.add_argument('--in_dir', type=str, default='data/interim/PlotVoxelwise')
    parser.add_argument('--out_dir', '-o', type=str, default='data/interim/PlotBaguette')
    parser.add_argument('--roi_plot', type=str, default='data/interim/PlotROIDecoding/roi_plot.pdf',
                        help='ROI decoding figure placed above participant 2 (decoding only)')
    parser.add_argument('--final_dir', type=str, default=None,
                        help='optional folder to copy the combined figures to')
    parser.add_argument('--font', type=str, default=None, help='TrueType font (default: Roboto or DejaVu Sans)')
    parser.add_argument('--start', type=int, default=50, help='first window (ms)')
    parser.add_argument('--stop', type=int, default=300, help='last window (ms, inclusive)')
    parser.add_argument('--step', type=int, default=50, help='window step (ms)')
    args = parser.parse_args()
    FONT = find_font(args.font)
    if args.name != 'decoding':
        args.roi_plot = None
    PlotBaguette(args).run()


if __name__ == '__main__':
    main()
