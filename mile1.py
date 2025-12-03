import cv2
import numpy as np
import os
import pickle
import uuid
import matplotlib.pyplot as plt  # For optional before/after visuals

def process_puzzle_image(image_path, output_dir, save_visuals=False):
    """
    Processes a single image: denoise, enhance (including edges), binarize, segment pieces.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image at {image_path}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Noise reduction
    denoised = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    
    # Image enhancement (contrast)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    
    # Explicit edge enhancement (new for updated requirement)
    edges = cv2.Canny(enhanced, 50, 150)  # Detect edges
    enhanced_edges = cv2.addWeighted(enhanced, 0.8, edges, 0.2, 0)  # Blend edges back for sharper outlines
    
    # Background removal via binarization
    binary = cv2.adaptiveThreshold(
        enhanced_edges, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2
    )
    
    # Clean up binary
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    
    # Segmentation
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    min_area = 1000  # Adjust based on dataset
    puzzle_pieces = []
    
    # Optional visuals: Save before/after for this image
    if save_visuals:
        visual_dir = os.path.join(output_dir, 'visuals')
        os.makedirs(visual_dir, exist_ok=True)
        before_after_path = os.path.join(visual_dir, f'before_after_{os.path.basename(image_path)}.png')
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        axs[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axs[0].set_title('Before Processing')
        axs[1].imshow(enhanced_edges, cmap='gray')
        axs[1].set_title('After Enhancement (Edges Sharpened)')
        plt.savefig(before_after_path)
        plt.close()
        print(f"Saved visual: {before_after_path}")
    
    for cnt in contours:
        if cv2.contourArea(cnt) > min_area:
            piece_id = str(uuid.uuid4())
            mask = np.zeros_like(gray)
            cv2.drawContours(mask, [cnt], -1, 255, -1)
            piece = cv2.bitwise_and(img, img, mask=mask)
            x, y, w, h = cv2.boundingRect(cnt)
            cropped = piece[y:y+h, x:x+w]
            piece_path = os.path.join(output_dir, f'piece_{piece_id}.png')
            cv2.imwrite(piece_path, cropped)
            edge_points = cnt
            puzzle_pieces.append({
                'id': piece_id,
                'contour': cnt,
                'edge_points': edge_points,
                'path': piece_path
            })
    
    return puzzle_pieces

def process_folder(folder_path, output_base_dir, save_visuals=False):
    """
    Processes all images in a folder.
    """
    folder_name = os.path.basename(folder_path)
    output_dir = os.path.join(output_base_dir, folder_name)
    os.makedirs(output_dir, exist_ok=True)
    
    all_pieces = {}
    
    for filename in os.listdir(folder_path):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            image_path = os.path.join(folder_path, filename)
            try:
                pieces = process_puzzle_image(image_path, output_dir, save_visuals)
                all_pieces[filename] = pieces
            except Exception as e:
                print(f"Error processing {filename}: {e}")
    
    # Store artifacts
    storage_path = os.path.join(output_dir, 'puzzle_pieces.pkl')
    with open(storage_path, 'wb') as f:
        pickle.dump(all_pieces, f)
    
    print(f"Processed folder '{folder_name}'. Artifacts stored at '{storage_path}'.")
    
    return all_pieces

# Example usage 
if __name__ == "__main__":
    dataset_base = r'C:\\Users\\Mohamed Amir\\Downloads\\test pro\\dataset'  # Your path
    output_base = './output'
    os.makedirs(output_base, exist_ok=True)
    
    folders = ['correct', 'puzzle_2x2', 'puzzle_4x4', 'puzzle_8x8']
    
    for folder in folders:
        folder_path = os.path.join(dataset_base, folder)
        if os.path.exists(folder_path):
            process_folder(folder_path, output_base, save_visuals=True)  # Enable visuals
        else:
            print(f"Folder '{folder}' not found at {folder_path}")