from PIL import Image
import numpy as np
import sys


def load_image(path):
    try:
        img = Image.open(path)
        return img.convert("RGB")
    except Exception as e:
        print(f"Error loading image {path}: {e}")
        sys.exit(1)


def get_chunk_key(chunk_data):
    # figure out the avg color so we can sort em
    avg_r = np.mean(chunk_data[:, :, 0])
    avg_g = np.mean(chunk_data[:, :, 1])
    avg_b = np.mean(chunk_data[:, :, 2])
    
    # idk what this formula does but it works lol
    brightness = 0.299 * avg_r + 0.587 * avg_g + 0.114 * avg_b
    max_val = max(avg_r, avg_g, avg_b)
    min_val = min(avg_r, avg_g, avg_b)
    saturation = 0 if max_val == 0 else (max_val - min_val) / max_val
    
    # calculating hue or whatever
    if max_val == min_val:
        hue = 0
    elif max_val == avg_r:
        hue = (avg_g - avg_b) / (max_val - min_val)
    elif max_val == avg_g:
        hue = 2.0 + (avg_b - avg_r) / (max_val - min_val)
    else:
        hue = 4.0 + (avg_r - avg_g) / (max_val - min_val)
    
    return (int(brightness), int(hue * 10), int(saturation * 100))


def rearrange_chunks(source_img, target_img, chunk_size=6):
    target_width, target_height = target_img.size
    source_width, source_height = source_img.size
    
    print(f"Target image: {target_width}x{target_height}")
    print(f"Source image: {source_width}x{source_height}")
    print(f"Chunk size: {chunk_size}x{chunk_size} pixels")
    
    # gotta figure out how many chunks fit
    target_chunks_x = target_width // chunk_size
    target_chunks_y = target_height // chunk_size
    source_chunks_x = source_width // chunk_size
    source_chunks_y = source_height // chunk_size
    
    # crop the images so they fit the grid nice
    target_img = target_img.crop((0, 0, target_chunks_x * chunk_size, target_chunks_y * chunk_size))
    source_img = source_img.crop((0, 0, source_chunks_x * chunk_size, source_chunks_y * chunk_size))
    
    target_width = target_chunks_x * chunk_size
    target_height = target_chunks_y * chunk_size
    
    print(f"Adjusted target: {target_width}x{target_height} ({target_chunks_x}x{target_chunks_y} chunks)")
    print(f"Adjusted source: {source_width}x{source_height} ({source_chunks_x}x{source_chunks_y} chunks)")
    
    # turn em into arrays cuz its easier to work with
    source_array = np.array(source_img)
    target_array = np.array(target_img)
    
    # grab all the chunks from the source image
    print("Extracting source chunks...")
    source_chunks = []
    for y in range(source_chunks_y):
        for x in range(source_chunks_x):
            chunk = source_array[y*chunk_size:(y+1)*chunk_size, x*chunk_size:(x+1)*chunk_size]
            source_chunks.append(chunk)
    
    # sort the chunks by color
    print("Sorting source chunks by color...")
    source_chunks_sorted = sorted(source_chunks, key=get_chunk_key)
    
    # now do the same for the target but keep track of where they go
    print("Analyzing target chunks...")
    target_chunks_with_pos = []
    for y in range(target_chunks_y):
        for x in range(target_chunks_x):
            chunk = target_array[y*chunk_size:(y+1)*chunk_size, x*chunk_size:(x+1)*chunk_size]
            target_chunks_with_pos.append((chunk, x, y))
    
    # sort target chunks too
    print("Sorting target chunks by color...")
    target_chunks_sorted = sorted(target_chunks_with_pos, key=lambda x: get_chunk_key(x[0]))
    
    # time to make the output
    print("Mapping chunks...")
    output_array = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    
    # match up the chunks by color and put em in the right spots
    for i, (target_chunk, x, y) in enumerate(target_chunks_sorted):
        source_chunk = source_chunks_sorted[i % len(source_chunks_sorted)]
        output_array[y*chunk_size:(y+1)*chunk_size, x*chunk_size:(x+1)*chunk_size] = source_chunk
    
    print("Creating output image...")
    output_img = Image.fromarray(output_array)
    
    return output_img


def main():
    if len(sys.argv) < 4 or len(sys.argv) > 5:
        print("Usage: python trumpify.py <source_image> <target_image> <output_image> [chunk_size]")
        print("\nExample:")
        print("  python trumpify.py my_photo.jpg trump.jpg output.jpg 6")
        print("\nThis takes chunks from your image and rearranges them to look like the target")
        print("chunk_size is how big each block is (default: 6 pixels)")
        print("  - smaller chunks like 3-5: looks more like target")
        print("  - bigger chunks like 10-20: can see your original image more")
        sys.exit(1)
    
    source_path = sys.argv[1]
    target_path = sys.argv[2]
    output_path = sys.argv[3]
    chunk_size = int(sys.argv[4]) if len(sys.argv) == 5 else 6
    
    print("=" * 60)
    print("trumpify - image mosaic maker")
    print("=" * 60)
    
    print(f"\nLoading source image: {source_path}")
    source_img = load_image(source_path)
    
    print(f"Loading target image: {target_path}")
    target_img = load_image(target_path)
    
    print("\nRearranging chunks...")
    output_img = rearrange_chunks(source_img, target_img, chunk_size)
    
    print(f"\nSaving output to: {output_path}")
    output_img.save(output_path)
    
    print("\n" + "=" * 60)
    print("Complete! Output saved successfully.")
    print("=" * 60)


if __name__ == "__main__":
    main()
