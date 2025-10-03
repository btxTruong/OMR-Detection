#!/usr/bin/env python3
# This shebang line allows the script to be executed directly on Unix-like systems
# WHY: Makes the script executable with "./detect_bubbles.py" instead of "python detect_bubbles.py"

"""
Bubble Detection Script for OMR Answer Sheets
Detects only circular bubbles and identifies regions based on vertical divider lines.

WHY: This module detects filled/unfilled bubbles on optical mark recognition (OMR) answer sheets
     for automated grading. It handles real-world challenges like text characters (0, 6, 9, Đ)
     that look circular but aren't answer bubbles.
"""

# Import OpenCV for image processing operations
import cv2  # WHY: Provides computer vision algorithms (edge detection, circle detection, image manipulation)

# Import NumPy for numerical operations and array manipulation
import numpy as np  # WHY: Fast array operations needed for image processing and statistical calculations

# Import JSON for saving configuration data in a structured format
import json  # WHY: Export bubble positions in a machine-readable format for other applications

# Import sys for system-level operations like exit codes
import sys  # WHY: Allows proper error handling and exit codes when script fails

# Import argparse for command-line argument parsing
import argparse  # WHY: Enables users to customize detection parameters via command line

# Import typing for type hints (better code documentation and IDE support)
from typing import (
    List,
    Dict,
    Tuple,
    Optional,
)  # WHY: Makes code more maintainable and catches type errors early

# Try to import pytesseract (OCR library) but don't fail if it's not installed
# WHY: OCR functionality is optional and not currently used, but prepared for future features
try:
    import pytesseract

    TESSERACT_AVAILABLE = True  # WHY: Flag to enable OCR features if library is present
except ImportError:
    TESSERACT_AVAILABLE = False  # WHY: Gracefully disable OCR if not installed


class BubbleDetector:
    """
    Main class for detecting bubbles on OMR answer sheets.

    WHY: Encapsulates all detection logic in one place for better organization and reusability.
         Object-oriented design allows multiple sheets to be processed with different configurations.
    """

    def __init__(
        self,
        image_path: str,  # WHY: Path to the image file to process
        region_names: Optional[
            List[str]
        ] = None,  # WHY: Custom region names (exam_code, student_code, answer)
        debug: bool = False,  # WHY: Enable saving intermediate images for troubleshooting
        paper_width_mm: float = 210,  # WHY: Real-world paper width for accurate mm measurements (A4 default)
        paper_height_mm: float = 297,  # WHY: Real-world paper height for accurate mm measurements (A4 default)
    ):
        """
        Initialize the bubble detector with an image and optional region names.

        WHY: Sets up all necessary data and validates inputs before starting detection.
             Loads the image once and converts to grayscale for efficient processing.
        """
        # Store the image path for reference in output files
        self.image_path = (
            image_path  # WHY: Needed for export_configuration to include source path
        )

        # Load the image from disk using OpenCV
        self.image = cv2.imread(
            image_path
        )  # WHY: Reads image file into memory as numpy array

        # Validate that image was loaded successfully
        if (
            self.image is None
        ):  # WHY: imread returns None if file doesn't exist or is invalid
            raise ValueError(
                f"Cannot load image from {image_path}"
            )  # WHY: Fail fast with clear error message

        # Convert BGR (OpenCV default) to grayscale for processing
        self.gray = cv2.cvtColor(self.image, cv2.COLOR_BGR2GRAY)
        # WHY: Grayscale simplifies processing (1 channel vs 3) and most algorithms don't need color

        # Get image dimensions
        self.height, self.width = self.image.shape[:2]
        # WHY: shape returns (height, width, channels), we only need first two
        #      Needed for coordinate validation and relative measurements

        # Set region names with Vietnamese defaults
        self.region_names = region_names or ["MÃ ĐỀ", "SỐ BÁO DANH", "PHẦN TÔ ĐÁP ÁN"]
        # WHY: Vietnamese names shown to user, but will be mapped to English in config export
        #      Default covers standard Vietnamese OMR sheet format

        # Store debug flag
        self.debug = (
            debug  # WHY: Controls whether to save intermediate processing images
        )

        # Store paper dimensions for pixel-to-mm conversion
        self.paper_width_mm = (
            paper_width_mm  # WHY: Real-world width for accurate measurements
        )
        self.paper_height_mm = (
            paper_height_mm  # WHY: Real-world height for accurate measurements
        )

        # Print initialization summary for user feedback
        print(
            f"✅ Loaded image: {self.width}x{self.height}px"
        )  # WHY: Confirms successful load
        print(
            f"📄 Paper size: {paper_width_mm}x{paper_height_mm}mm"
        )  # WHY: Shows conversion parameters
        print(
            f"🔍 Looking for regions: {', '.join(self.region_names)}"
        )  # WHY: Shows what will be detected

    def save_debug_image(self, image, name):
        """
        Save debug image if debug mode is enabled.

        WHY: Helps users troubleshoot detection issues by seeing intermediate processing steps.
             Only saves when requested to avoid cluttering disk.
        """
        if self.debug:  # WHY: Only save if debug flag is enabled
            cv2.imwrite(
                f"debug_{name}.jpg", image
            )  # WHY: Prefix with "debug_" for easy identification
            print(f"   💾 Saved debug_{name}.jpg")  # WHY: Confirm file was saved

    def detect_vertical_lines(self) -> List[int]:
        """
        Detect vertical lines that separate regions (exam_code | student_code | answer).

        WHY: OMR sheets use vertical lines to divide sections. Finding these lines
             allows us to automatically assign bubbles to correct regions without hardcoding positions.

        Returns:
            List of X coordinates where vertical separator lines are located.
        """
        print("\n🔍 Detecting vertical separator lines...")  # WHY: User feedback

        # Step 1: Detect edges using Canny edge detection
        edges = cv2.Canny(self.gray, 50, 150, apertureSize=3)
        # WHY: Canny finds sharp intensity changes (edges). Parameters:
        #      - 50: low threshold (ignore weak edges)
        #      - 150: high threshold (keep strong edges)
        #      - apertureSize=3: size of Sobel kernel for gradient calculation
        #      These values work well for printed lines on paper

        self.save_debug_image(
            edges, "01_edges"
        )  # WHY: Show edge detection result for debugging

        # Step 2: Detect lines using Hough Line Transform (probabilistic variant)
        lines = cv2.HoughLinesP(
            edges,  # WHY: Input must be edge-detected image
            rho=1,  # WHY: Distance resolution in pixels (1px = finest resolution)
            theta=np.pi / 180,  # WHY: Angle resolution in radians (1 degree increments)
            threshold=100,  # WHY: Minimum votes needed to detect a line (filters noise)
            minLineLength=self.height
            * 0.3,  # WHY: Lines must be at least 30% of image height to be region separators
            maxLineGap=20,  # WHY: Allow 20px gaps in lines (handles imperfect printing)
        )

        # Step 3: Filter for vertical lines only
        vertical_lines = []  # WHY: Store X coordinates of vertical lines
        if lines is not None:  # WHY: HoughLinesP returns None if no lines found
            for line in lines:  # WHY: Process each detected line
                x1, y1, x2, y2 = line[0]  # WHY: Extract line endpoints

                # Calculate line angle in degrees
                angle = abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
                # WHY: arctan2(dy, dx) gives angle. Multiply by 180/π to convert radians to degrees
                #      abs() because we don't care about direction (90° or -90° both vertical)

                # Keep only nearly vertical lines (85-95 degrees)
                if 85 <= angle <= 95:  # WHY: Allow ±5° tolerance for imperfect scans
                    x = (
                        (x1 + x2) // 2
                    )  # WHY: Use midpoint X as line position (// = integer division)

                    # Ignore lines too close to edges (not region separators)
                    if x > self.width * 0.1 and x < self.width * 0.9:
                        # WHY: Lines within 10% of left/right edge are likely page borders, not region separators
                        vertical_lines.append(x)  # WHY: Store X coordinate

        # Step 4: Remove duplicate detections (same line detected multiple times)
        vertical_lines = sorted(list(set(vertical_lines)))
        # WHY: set() removes duplicates, list() converts back, sorted() orders left to right

        # Step 5: Merge nearby lines (same physical line detected at slightly different X)
        merged_lines = []  # WHY: Store final deduplicated line positions
        if vertical_lines:  # WHY: Only process if we found any lines
            current = vertical_lines[0]  # WHY: Start with leftmost line
            for x in vertical_lines[1:]:  # WHY: Compare each line to current
                if x - current < 30:  # WHY: If within 30px, it's probably the same line
                    current = (
                        current + x
                    ) // 2  # WHY: Average the positions for more accuracy
                else:  # WHY: If far apart, it's a different line
                    merged_lines.append(current)  # WHY: Save the previous line
                    current = x  # WHY: Start tracking this new line
            merged_lines.append(current)  # WHY: Don't forget the last line

        # Print result for user feedback
        print(
            f"   ✅ Found {len(merged_lines)} vertical separator lines at: {merged_lines}"
        )
        # WHY: Shows X coordinates where regions are divided

        return merged_lines  # WHY: Return X coordinates for use in region assignment

    def detect_circles_hough(
        self,
        min_radius=18,
        max_radius=35,  # WHY: Bubble size range in pixels (18px too small = text, >35px too large = not bubbles)
    ) -> List[Tuple[int, int, int]]:
        """
        Detect circles using Hough Circle Transform.

        WHY: Hough Circle Transform is specifically designed to find circular shapes even with imperfect edges.
             Perfect for detecting bubble outlines on OMR sheets.

        Returns:
            List of tuples: [(x, y, radius), ...] for each detected circle
        """
        print(
            f"\n🔍 Detecting circles (radius {min_radius}-{max_radius}px)..."
        )  # WHY: User feedback

        # Step 1: Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(self.gray, (9, 9), 2)
        # WHY: Smoothing reduces noise that could cause false circle detections
        #      (9,9) kernel size: larger = more blur but preserves bubble edges
        #      2 = sigma (standard deviation): controls blur amount

        self.save_debug_image(blurred, "02_blurred")  # WHY: Show preprocessing result

        # Step 2: Detect circles using Hough Circle Transform
        circles = cv2.HoughCircles(
            blurred,  # WHY: Input must be grayscale image (preferably blurred)
            cv2.HOUGH_GRADIENT,  # WHY: Detection method (gradient-based, most common)
            dp=1,  # WHY: Inverse ratio of accumulator resolution (1 = same as image resolution)
            minDist=20,  # WHY: Minimum distance between circle centers (prevents detecting same bubble twice)
            param1=50,  # WHY: Higher threshold for Canny edge detection (50 works for printed sheets)
            param2=25,  # WHY: Accumulator threshold (lower = more sensitive = more detections)
            minRadius=min_radius,  # WHY: Ignore circles smaller than actual bubbles
            maxRadius=max_radius,  # WHY: Ignore circles larger than actual bubbles
        )
        # WHY: These parameters balance between detecting all bubbles and avoiding false positives

        # Step 3: Handle case where no circles found
        if circles is None:  # WHY: HoughCircles returns None if nothing detected
            print("   ⚠️  No circles detected")  # WHY: Inform user
            return []  # WHY: Return empty list (consistent return type)

        # Step 4: Convert to integer coordinates
        circles = np.uint16(np.around(circles))
        # WHY: around() rounds floats to nearest integer, uint16 converts to unsigned 16-bit int
        #      Pixel coordinates must be integers

        initial_count = len(circles[0])  # WHY: Track how many before filtering
        print(f"   Found {initial_count} potential circles")  # WHY: User feedback

        # Step 5: Convert to Python list of tuples
        detected = [(int(x), int(y), int(r)) for x, y, r in circles[0]]
        # WHY: Convert from numpy array to list for easier manipulation
        #      circles[0] because HoughCircles returns nested array structure

        # Step 6: Apply position-based filtering
        filtered_position = self.filter_circles_by_position(detected)
        # WHY: Remove circles that aren't in bubble rows (like isolated numbers/letters)

        # Step 7: Apply content-based filtering
        filtered_final = self.filter_circles_by_text_density(filtered_position)
        # WHY: Remove text characters that look circular (0, 6, 9, Đ)

        # Print final count
        print(
            f"   ✅ Detected {len(filtered_final)} circles (filtered {initial_count - len(filtered_final)} total)"
        )
        # WHY: Shows how many false positives were removed

        return filtered_final  # WHY: Return clean list of actual bubbles

    def filter_circles_by_position(
        self, circles: List[Tuple[int, int, int]]
    ) -> List[Tuple[int, int, int]]:
        """
        Filter circles that are likely letters/numbers based on position.

        WHY: Real bubbles appear in regular horizontal rows with multiple bubbles per row.
             Isolated circles (like letters/numbers) appear alone at random Y positions.
             This filters out 90% of false positives very quickly.
        """
        if not circles:  # WHY: Handle empty input
            return []

        filtered = []  # WHY: Store circles that pass the filter

        # Step 1: Extract all Y coordinates (vertical positions)
        y_positions = [y for _, y, _ in circles]  # WHY: Unpack tuples, keep only Y

        # Step 2: Create histogram of Y positions to find common rows
        y_hist, y_edges = np.histogram(y_positions, bins=50)
        # WHY: Histogram counts how many circles appear at each Y level
        #      50 bins divides image into 50 horizontal bands
        #      If multiple circles at same Y = probably a bubble row

        # Step 3: Identify Y positions with multiple circles (bubble rows)
        bubble_rows = []  # WHY: Store Y coordinates of rows that have bubbles
        for i in range(len(y_hist)):  # WHY: Check each histogram bin
            if (
                y_hist[i] >= 3
            ):  # WHY: At least 3 circles at this Y = probably a bubble row
                y_center = (y_edges[i] + y_edges[i + 1]) / 2  # WHY: Get center Y of bin
                bubble_rows.append(y_center)  # WHY: Remember this row position

        # Step 4: Keep circles that are in bubble rows
        for x, y, r in circles:  # WHY: Check each detected circle
            is_in_bubble_row = False  # WHY: Assume not in row until proven otherwise

            for row_y in bubble_rows:  # WHY: Check against each known bubble row
                if (
                    abs(y - row_y) < r * 3
                ):  # WHY: Within 3 radii of row center = same row
                    # WHY: r*3 tolerance handles slight misalignment between bubbles
                    is_in_bubble_row = True
                    break  # WHY: No need to check other rows

            if is_in_bubble_row:  # WHY: Only keep circles in bubble rows
                filtered.append((x, y, r))  # WHY: Add to output list

        return filtered  # WHY: Return filtered circles

    def is_valid_bubble(self, x: int, y: int, r: int) -> bool:
        """
        Check if a detected circle is a valid bubble (not text like 0, 6, 9, O, Đ).

        WHY: The hardest problem in OMR detection is distinguishing circular text from bubbles.
             This uses three independent metrics to identify text characters:
             1. Edge density (text has complex strokes, bubbles have clean outlines)
             2. Intensity variance (text varies in darkness, bubbles are uniform)
             3. Circularity (text is irregular, bubbles are perfectly round)

        Returns:
            True if it's a valid bubble, False if it's text
        """
        # Step 1: Extract region around the circle with margin
        margin = int(r * 0.3)  # WHY: 30% margin around circle to capture full edge
        y1, y2 = (
            max(0, y - r - margin),
            min(self.height, y + r + margin),
        )  # WHY: Vertical bounds with clipping
        x1, x2 = (
            max(0, x - r - margin),
            min(self.width, x + r + margin),
        )  # WHY: Horizontal bounds with clipping
        # WHY: max(0, ...) and min(height/width, ...) prevent going outside image boundaries

        roi = self.gray[
            y1:y2, x1:x2
        ]  # WHY: Extract Region Of Interest from grayscale image
        if roi.size == 0:  # WHY: Check if extraction failed (edge case)
            return False  # WHY: Can't analyze empty region, reject it

        # Step 2: Create circular mask (only analyze pixels inside circle)
        mask = np.zeros(
            roi.shape, dtype=np.uint8
        )  # WHY: Create black image same size as ROI
        center = (r + margin, r + margin)  # WHY: Circle center relative to ROI
        cv2.circle(
            mask, center, r, 255, -1
        )  # WHY: Draw filled white circle (-1 = filled)
        # WHY: Mask ensures we only analyze the circular region, ignoring surrounding area

        # Step 3: Calculate edge density (how complex is the interior?)
        edges = cv2.Canny(roi, 50, 150)  # WHY: Detect edges within the ROI
        edges_masked = cv2.bitwise_and(
            edges, edges, mask=mask
        )  # WHY: Keep only edges inside circle
        edge_pixels = np.sum(edges_masked > 0)  # WHY: Count pixels with edges
        circle_area = np.sum(mask > 0)  # WHY: Count total pixels in circle
        edge_density = edge_pixels / circle_area if circle_area > 0 else 0
        # WHY: edge_density = fraction of circle that contains edges
        #      High density = complex internal structure = probably text
        #      Low density = simple outline = probably bubble

        # Step 4: Calculate intensity variance (how uniform is the fill?)
        masked_pixels = roi[mask > 0]  # WHY: Get only pixels inside circle
        if len(masked_pixels) == 0:  # WHY: Safety check
            return False
        intensity_std = np.std(
            masked_pixels
        )  # WHY: Standard deviation of pixel intensities
        # WHY: Low std = uniform color (empty bubble or solid fill) = probably bubble
        #      High std = varying darkness (font strokes) = probably text

        # Step 5: Calculate circularity (how round is the shape?)
        contours, _ = cv2.findContours(
            edges_masked, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # WHY: Find outlines of shapes in the edge image
        #      RETR_EXTERNAL = only outer contours
        #      CHAIN_APPROX_SIMPLE = compress contour to save memory

        circularity = 0  # WHY: Default to 0 (not circular)
        if contours:  # WHY: Only calculate if contours found
            largest_contour = max(
                contours, key=cv2.contourArea
            )  # WHY: Get biggest contour
            perimeter = cv2.arcLength(
                largest_contour, True
            )  # WHY: Measure perimeter length
            area = cv2.contourArea(largest_contour)  # WHY: Measure enclosed area
            if perimeter > 0:  # WHY: Avoid division by zero
                circularity = 4 * np.pi * area / (perimeter * perimeter)
                # WHY: This formula gives 1.0 for perfect circle, <1.0 for irregular shapes
                #      Formula: 4πA/P² where A=area, P=perimeter
                #      Perfect circle: A=πr², P=2πr → 4π(πr²)/(2πr)² = 1

        # Step 6: Make decision based on all three metrics
        is_likely_text = (
            edge_density > 0.28 and intensity_std > 70 and circularity < 0.55
        )
        # WHY: Only reject if ALL THREE conditions indicate text:
        #      - edge_density > 0.28: More than 28% of circle contains edges (complex)
        #      - intensity_std > 70: High variation in darkness (varying stroke thickness)
        #      - circularity < 0.55: Shape is less than 55% circular (irregular)
        # WHY: Using AND (not OR) prevents false negatives - real bubbles might fail one test but not all three

        is_bubble = not is_likely_text  # WHY: Invert logic (bubble = not text)

        # Step 7: Debug output if enabled
        if self.debug:  # WHY: Only print when debugging
            status = "BUBBLE" if is_bubble else "TEXT"  # WHY: Human-readable label
            print(
                f"   [{status}] ({x},{y}) r={r}: edge={edge_density:.3f}, std={intensity_std:.1f}, circ={circularity:.2f}"
            )
            # WHY: Shows metrics so user can tune thresholds if needed

        return is_bubble  # WHY: True = keep this circle, False = reject it

    def filter_circles_by_text_density(
        self, circles: List[Tuple[int, int, int]]
    ) -> List[Tuple[int, int, int]]:
        """
        Filter out circles in header areas and text characters.

        WHY: This is the final filter that removes:
             1. Circles in header area (region titles, student name, etc.)
             2. Text characters that look circular (0, 6, 9, Đ)
        """
        if not circles:  # WHY: Handle empty input
            return []

        filtered = []  # WHY: Store circles that pass all filters

        # Define header threshold
        header_threshold = (
            460  # WHY: Y coordinate where bubbles start (measured from image)
        )
        # WHY: First bubble row appears around Y=470-500, so 460 is safe cutoff
        #      Everything above this line is headers, not answer bubbles

        # Apply filters
        for x, y, r in circles:  # WHY: Check each circle
            # Filter 1: Skip header area
            if y < header_threshold:  # WHY: If circle is in header area
                continue  # WHY: Skip to next circle (don't add to filtered list)

            # Filter 2: Skip text characters
            if not self.is_valid_bubble(
                x, y, r
            ):  # WHY: Use sophisticated text detection
                continue  # WHY: Skip circles identified as text

            # Passed all filters
            filtered.append((x, y, r))  # WHY: This is a valid bubble, keep it

        return filtered  # WHY: Return clean list of bubbles

    def assign_circles_to_regions(
        self,
        circles: List[Tuple[int, int, int]],  # WHY: All detected bubbles
        vertical_lines: List[int],  # WHY: X coordinates of region separator lines
    ) -> Dict[str, List[Tuple[int, int, int]]]:
        """
        Assign circles to regions based on vertical separator lines.

        WHY: OMR sheets are divided into regions (exam_code | student_code | answer).
             This groups bubbles by which region they belong to based on their X coordinate.

        Returns:
            Dictionary: {region_name: [list of bubbles in that region]}
        """
        if not circles:  # WHY: Handle empty input
            return {}

        print("\n🔍 Assigning circles to regions...")  # WHY: User feedback

        # Step 1: Create region boundaries
        boundaries = [0] + vertical_lines + [self.width]
        # WHY: [0, line1, line2, width] creates regions:
        #      Region 0: x=0 to line1
        #      Region 1: x=line1 to line2
        #      Region 2: x=line2 to width

        regions = {}  # WHY: Store bubbles grouped by region

        # Step 2: Assign each circle to a region
        for i in range(len(boundaries) - 1):  # WHY: Iterate through region boundaries
            x_min = boundaries[i]  # WHY: Left edge of region
            x_max = boundaries[i + 1]  # WHY: Right edge of region

            # Find all circles in this X range
            region_circles = [(x, y, r) for x, y, r in circles if x_min <= x < x_max]
            # WHY: List comprehension filters circles by X coordinate
            #      x_min <= x < x_max: circle must be within region boundaries

            # Store region if it has bubbles and we have a name for it
            if region_circles and i < len(
                self.region_names
            ):  # WHY: Check both conditions
                region_name = self.region_names[
                    i
                ]  # WHY: Get name for this region index
                regions[region_name] = (
                    region_circles  # WHY: Store bubbles under region name
                )
                print(
                    f"   ✅ Region '{region_name}': {len(region_circles)} bubbles (x: {x_min}-{x_max})"
                )
                # WHY: Confirm assignment and show X range

        # Step 3: Warn about unassigned circles
        unassigned = len(circles) - sum(len(v) for v in regions.values())
        # WHY: Total circles minus sum of all region circles = unassigned count
        if unassigned > 0:  # WHY: Only warn if there are unassigned circles
            print(f"   ⚠️  {unassigned} bubbles not assigned to any region")
            # WHY: Alerts user that some bubbles fell outside expected regions

        return regions  # WHY: Return dictionary of region assignments

    def analyze_grid_structure(
        self,
        circles: List[Tuple[int, int, int]],  # WHY: All bubbles in one region
    ) -> Optional[Dict]:
        """
        Analyze the grid structure of bubbles.

        WHY: Bubbles are arranged in a regular grid (rows and columns).
             This analyzes the grid to extract:
             - Start position (top-left bubble)
             - Spacing between bubbles (X and Y)
             - Number of rows and columns
             - Actual position of each row and column (for irregular grids)

        Returns:
            Dictionary with grid parameters, or None if insufficient bubbles
        """
        if len(circles) < 2:  # WHY: Need at least 2 bubbles to measure spacing
            return None

        # Step 1: Sort bubbles by Y coordinate (top to bottom)
        sorted_by_y = sorted(circles, key=lambda c: c[1])
        # WHY: lambda c: c[1] extracts Y coordinate from (x,y,r) tuple
        #      Sorting groups bubbles into rows

        # Step 2: Group bubbles into rows
        rows = []  # WHY: Store list of rows (each row is a list of bubbles)
        current_row = [sorted_by_y[0]]  # WHY: Start first row with topmost bubble
        row_tolerance = 15  # WHY: Bubbles within 15px vertically are same row

        for circle in sorted_by_y[1:]:  # WHY: Process remaining bubbles
            if abs(circle[1] - current_row[0][1]) < row_tolerance:
                # WHY: Compare Y coordinate with first bubble in current row
                #      If within tolerance, it's same row
                current_row.append(circle)  # WHY: Add to current row
            else:  # WHY: Y difference too large, it's a new row
                rows.append(
                    sorted(current_row, key=lambda c: c[0])
                )  # WHY: Sort row left-to-right, save it
                current_row = [circle]  # WHY: Start new row with this bubble

        if current_row:  # WHY: Don't forget the last row
            rows.append(
                sorted(current_row, key=lambda c: c[0])
            )  # WHY: Sort and save final row

        # Step 3: Calculate horizontal spacing (between columns)
        spacing_x = []  # WHY: Store all X spacing measurements
        for row in rows:  # WHY: Measure spacing in each row
            if len(row) > 1:  # WHY: Need at least 2 bubbles to measure spacing
                for i in range(len(row) - 1):  # WHY: Compare consecutive bubbles
                    spacing_x.append(
                        row[i + 1][0] - row[i][0]
                    )  # WHY: Distance = next_x - current_x

        # Step 4: Calculate vertical spacing (between rows)
        spacing_y = []  # WHY: Store all Y spacing measurements
        for i in range(len(rows) - 1):  # WHY: Compare consecutive rows
            if rows[i] and rows[i + 1]:  # WHY: Both rows must have bubbles
                spacing_y.append(
                    rows[i + 1][0][1] - rows[i][0][1]
                )  # WHY: Distance = next_row_y - current_row_y

        # Step 5: Calculate average spacing
        avg_spacing_x = np.median(spacing_x) if spacing_x else 0
        avg_spacing_y = np.median(spacing_y) if spacing_y else 0
        # WHY: Use median (not mean) because it's robust to outliers
        #      If some bubbles are misaligned, median isn't affected

        # Step 6: Get grid parameters
        bubbles_per_row = max(len(row) for row in rows) if rows else 0
        # WHY: Maximum row length = number of columns

        start_x, start_y, avg_radius = rows[0][0] if rows and rows[0] else (0, 0, 0)
        # WHY: First bubble in first row = top-left corner (grid start position)
        #      Unpack (x, y, radius) tuple

        # Step 7: Extract actual column X positions
        longest_row = max(rows, key=len) if rows else []
        # WHY: Use longest row (most complete) to get all column positions
        #      Some rows might have missing bubbles

        column_x_positions = [int(x) for x, y, r in longest_row]
        # WHY: Extract X coordinate from each bubble in longest row
        #      int() converts to integer pixel coordinates

        column_x_positions_mm = [self.convert_to_a4_mm(x) for x in column_x_positions]
        # WHY: Convert pixel positions to real-world millimeters
        #      Useful for physical measurement and calibration

        # Step 8: Extract actual row Y positions
        row_y_positions = [int(row[0][1]) for row in rows if row]
        # WHY: Get Y coordinate of first bubble in each row
        #      [0][1] = first bubble, Y coordinate

        row_y_positions_mm = [self.convert_to_a4_mm(y) for y in row_y_positions]
        # WHY: Convert pixel positions to real-world millimeters

        # Step 9: Return all grid parameters
        return {
            "startX": start_x,  # WHY: X pixel coordinate of top-left bubble
            "startY": start_y,  # WHY: Y pixel coordinate of top-left bubble
            "spacingX": float(
                avg_spacing_x
            ),  # WHY: Average horizontal spacing in pixels
            "spacingY": float(avg_spacing_y),  # WHY: Average vertical spacing in pixels
            "radius": float(avg_radius),  # WHY: Bubble radius in pixels
            "rows": len(rows),  # WHY: Number of rows detected
            "bubblesPerRow": bubbles_per_row,  # WHY: Maximum number of columns
            "totalBubbles": len(circles),  # WHY: Total bubbles in this region
            "columnXPositions": column_x_positions,  # WHY: Actual X position of each column (pixels)
            "columnXPositions_mm": column_x_positions_mm,  # WHY: Actual X position of each column (mm)
            "rowYPositions": row_y_positions,  # WHY: Actual Y position of each row (pixels)
            "rowYPositions_mm": row_y_positions_mm,  # WHY: Actual Y position of each row (mm)
        }
        # WHY: Comprehensive grid info allows accurate bubble positioning even with irregular grids

    def convert_to_a4_mm(self, px_value: float) -> float:
        """
        Convert pixel values to paper millimeters based on configured paper size.

        WHY: Pixel measurements depend on scan resolution. Converting to millimeters
             gives real-world measurements that work across different scan resolutions.

        Args:
            px_value: Distance in pixels

        Returns:
            Distance in millimeters on physical paper
        """
        scale_x = self.paper_width_mm / self.width  # WHY: mm per pixel horizontally
        scale_y = self.paper_height_mm / self.height  # WHY: mm per pixel vertically
        scale = (scale_x + scale_y) / 2  # WHY: Average of X and Y scales
        # WHY: Averaging handles slight aspect ratio differences
        #      Assumes paper was scanned without significant distortion

        return px_value * scale  # WHY: Convert pixels to millimeters

    def export_configuration(self, output_path: str = "bubble_config.json"):
        """
        Detect all bubbles and export configuration to JSON file.

        WHY: This is the main function that runs the entire detection pipeline
             and saves results in a structured format for other applications to use.

        Returns:
            Configuration dictionary, or None if detection failed
        """
        # Print header
        print("\n" + "=" * 60)
        print("🎯 BUBBLE DETECTION & CONFIGURATION EXPORT")
        print("=" * 60)
        # WHY: Visual separator for user feedback

        # Step 1: Detect vertical separator lines
        vertical_lines = self.detect_vertical_lines()
        # WHY: Must find region boundaries before detecting bubbles

        # Step 2: Detect all circles (bubbles)
        circles = self.detect_circles_hough()
        # WHY: Find all bubble candidates using Hough transform

        # Step 3: Handle case where no bubbles found
        if not circles:  # WHY: Can't continue without bubbles
            print("\n❌ No bubbles detected. Cannot export configuration.")
            print("\n💡 Suggestions:")
            print("   1. Run with --debug to see intermediate images")
            print("   2. Try --min-radius 5 --max-radius 50 for wider range")
            print("   3. Check if image has good contrast")
            # WHY: Give user actionable troubleshooting steps
            return None

        # Step 4: Assign bubbles to regions
        regions = self.assign_circles_to_regions(circles, vertical_lines)
        # WHY: Group bubbles by region (exam_code, student_code, answer)

        # Step 5: Initialize configuration data structure
        config_data = {
            "image": {
                "path": self.image_path,  # WHY: Source file for reference
                "width": self.width,  # WHY: Image dimensions for validation
                "height": self.height,
            },
            "paper": {
                "width_mm": self.paper_width_mm,  # WHY: Physical paper dimensions
                "height_mm": self.paper_height_mm,  # WHY: Needed for pixel-to-mm conversion
            },
            "regions": {},  # WHY: Will be filled with region data
            "detected_circles": {"total": len(circles)},  # WHY: Overall statistics
        }

        # Step 6: Map Vietnamese names to English keys
        region_name_mapping = {
            "MÃ ĐỀ": "exam_code",  # WHY: English key for exam code bubbles
            "SỐ BÁO DANH": "student_code",  # WHY: English key for student ID bubbles
            "PHẦN TÔ ĐÁP ÁN": "answer",  # WHY: English key for answer bubbles
        }
        # WHY: English keys make JSON easier to use in code (no Unicode issues)
        #      Vietnamese names only shown to user during detection

        # Step 7: Analyze and export each region
        for region_name, region_circles in regions.items():  # WHY: Process each region
            grid_config = self.analyze_grid_structure(region_circles)
            # WHY: Extract grid parameters (spacing, positions, etc.)

            if grid_config:  # WHY: Only export if analysis succeeded
                # Convert pixel measurements to millimeters
                config_mm = {
                    "startX_mm": self.convert_to_a4_mm(grid_config["startX"]),
                    "startY_mm": self.convert_to_a4_mm(grid_config["startY"]),
                    "spacingX_mm": self.convert_to_a4_mm(grid_config["spacingX"]),
                    "spacingY_mm": self.convert_to_a4_mm(grid_config["spacingY"]),
                    "radius_mm": self.convert_to_a4_mm(grid_config["radius"]),
                    **grid_config,  # WHY: Include all grid parameters (pixels + mm)
                }
                # WHY: Store both pixel and mm measurements for flexibility

                # Use English region name for JSON key
                config_key = region_name_mapping.get(region_name, region_name)
                # WHY: Map Vietnamese to English, fallback to original if not in mapping

                config_data["regions"][config_key] = config_mm  # WHY: Store region data
                config_data["detected_circles"][config_key] = len(
                    region_circles
                )  # WHY: Store bubble count

        # Step 8: Write JSON file
        with open(output_path, "w", encoding="utf-8") as f:
            # WHY: "w" = write mode (overwrite if exists)
            #      encoding="utf-8" = proper Unicode support for Vietnamese text
            json.dump(config_data, f, indent=2, ensure_ascii=False)
            # WHY: indent=2 = pretty-print with 2-space indentation
            #      ensure_ascii=False = keep Unicode characters readable

        print(f"\n✅ Configuration exported to: {output_path}")

        # Step 9: Print summary
        print("\n" + "=" * 60)
        print("📊 DETECTION SUMMARY")
        print("=" * 60)
        print(f"\n📦 Image: {self.width}x{self.height}px")
        print(f"🔵 Total circles detected: {len(circles)}")

        for region_name, config in config_data["regions"].items():
            print(f"\n📍 {region_name.upper()}:")
            print(f"   - Bubbles: {config['totalBubbles']}")
            print(f"   - Rows: {config['rows']}")
            print(f"   - Bubbles/row: {config['bubblesPerRow']}")
            print(
                f"   - Start: ({config['startX_mm']:.2f}mm, {config['startY_mm']:.2f}mm)"
            )
            print(
                f"   - Spacing: X={config['spacingX_mm']:.2f}mm, Y={config['spacingY_mm']:.2f}mm"
            )
        # WHY: Human-readable summary for user

        print("\n" + "=" * 60)

        return config_data  # WHY: Return data for programmatic use

    def visualize_detection(self, output_path: str = "detected_bubbles.jpg"):
        """
        Create a visualization of detected bubbles with colored overlays.

        WHY: Visual confirmation helps users verify detection accuracy.
             Colored circles show which bubbles were detected and which region they belong to.
        """
        # Step 1: Re-run detection (visualization is independent)
        vertical_lines = self.detect_vertical_lines()
        circles = self.detect_circles_hough()

        if not circles:  # WHY: Can't visualize without bubbles
            print("\n⚠️  Cannot create visualization - no circles detected")
            return

        regions = self.assign_circles_to_regions(circles, vertical_lines)

        # Step 2: Create output image (copy of original)
        output = self.image.copy()  # WHY: Don't modify original image

        # Step 3: Draw vertical separator lines in magenta
        for vline in vertical_lines:  # WHY: Show region boundaries
            cv2.line(output, (vline, 0), (vline, self.height), (255, 0, 255), 2)
            # WHY: (vline,0) to (vline,height) = vertical line
            #      (255,0,255) = magenta color in BGR
            #      2 = line thickness in pixels

        # Step 4: Define colors for each region
        colors = [
            (255, 0, 0),  # WHY: Blue (BGR format) for first region
            (0, 255, 0),  # WHY: Green for second region
            (0, 0, 255),  # WHY: Red for third region
            (255, 255, 0),  # WHY: Cyan for fourth region (if exists)
            (255, 0, 255),  # WHY: Magenta for fifth region (if exists)
            (0, 255, 255),  # WHY: Yellow for sixth region (if exists)
        ]
        # WHY: Different color for each region makes them visually distinct

        # Step 5: Draw circles for each region
        for idx, (region_name, region_circles) in enumerate(regions.items()):
            color = colors[
                idx % len(colors)
            ]  # WHY: Cycle through colors if more than 6 regions

            for x, y, r in region_circles:  # WHY: Draw each bubble
                cv2.circle(output, (x, y), r, color, 2)  # WHY: Circle outline
                cv2.circle(output, (x, y), 2, color, 3)  # WHY: Center dot (3px thick)
            # WHY: Outline shows detected bubble boundary, dot shows center point

        # Step 6: Add legend showing region names and bubble counts
        y_offset = 30  # WHY: Start 30px from top
        for idx, region_name in enumerate(regions.keys()):
            color = colors[idx % len(colors)]  # WHY: Match color to region
            cv2.putText(
                output,
                f"{region_name}: {len(regions[region_name])} bubbles",  # WHY: Region name and count
                (10, y_offset),  # WHY: Position at left edge, offset vertically
                cv2.FONT_HERSHEY_SIMPLEX,  # WHY: Clear, readable font
                0.7,  # WHY: Font scale (size)
                color,  # WHY: Match region color
                2,  # WHY: Text thickness
            )
            y_offset += 35  # WHY: Move down for next legend entry

        # Step 7: Save visualization image
        cv2.imwrite(output_path, output)  # WHY: Write to disk
        print(f"\n🎨 Visualization saved to: {output_path}")


def main():
    """
    Main execution function - parses command line arguments and runs detection.

    WHY: Entry point when script is run from command line.
         Handles argument parsing, error handling, and user interaction.
    """
    # Step 1: Set up command-line argument parser
    parser = argparse.ArgumentParser(
        description="Detect circular bubbles in OMR answer sheets"
    )  # WHY: Provides help text and automatic --help generation

    # Required argument: image file path
    parser.add_argument("image_path", help="Path to the answer sheet image")
    # WHY: Positional argument (no -- prefix) that must be provided

    # Optional: custom region names
    parser.add_argument(
        "--regions",
        nargs="+",  # WHY: Accept multiple space-separated values
        help='Region names to detect (e.g., "MÃ ĐỀ" "SỐ BÁO DANH" "PHẦN TÔ ĐÁP ÁN")',
    )  # WHY: Allow user to customize region names for different OMR formats

    # Optional: output file path
    parser.add_argument(
        "--output", default="bubble_config.json", help="Output JSON file path"
    )  # WHY: Allow custom output location, default to current directory

    # Optional: visualization output path
    parser.add_argument(
        "--visualize",
        default="detected_bubbles.jpg",
        help="Output visualization image path",
    )  # WHY: Allow custom visualization location

    # Optional: minimum bubble radius
    parser.add_argument(
        "--min-radius", type=int, default=8, help="Minimum bubble radius in pixels"
    )  # WHY: Adjust for different bubble sizes (smaller radius = detect smaller circles)

    # Optional: maximum bubble radius
    parser.add_argument(
        "--max-radius", type=int, default=35, help="Maximum bubble radius in pixels"
    )  # WHY: Adjust for different bubble sizes (larger radius = detect bigger circles)

    # Optional: debug mode
    parser.add_argument(
        "--debug", action="store_true", help="Save debug images showing detection steps"
    )  # WHY: action="store_true" = flag is False by default, True when present

    # Optional: paper width
    parser.add_argument(
        "--paper-width",
        type=float,
        default=210,
        help="Paper width in millimeters (default: 210 for A4)",
    )  # WHY: Customize for different paper sizes (A4, Letter, etc.)

    # Optional: paper height
    parser.add_argument(
        "--paper-height",
        type=float,
        default=297,
        help="Paper height in millimeters (default: 297 for A4)",
    )  # WHY: Customize for different paper sizes

    # Step 2: Parse command-line arguments
    args = parser.parse_args()  # WHY: Converts command line string to Python objects

    # Step 3: Run detection with error handling
    try:  # WHY: Catch errors and show user-friendly messages instead of crash
        # Create detector instance
        detector = BubbleDetector(
            args.image_path,  # WHY: Image to process
            args.regions,  # WHY: Custom region names (or None for defaults)
            args.debug,  # WHY: Debug flag
            args.paper_width,  # WHY: Paper width for mm conversion
            args.paper_height,  # WHY: Paper height for mm conversion
        )

        # Run detection and export configuration
        config = detector.export_configuration(args.output)
        # WHY: Main detection pipeline - returns None if failed

        if config:  # WHY: Only create visualization if detection succeeded
            detector.visualize_detection(args.visualize)
            # WHY: Create visual confirmation image

            # Print success message with file locations
            print("\n✅ Done! Check:")
            print(f"   - {args.output} (configuration)")
            print(f"   - {args.visualize} (visualization)")
            if args.debug:
                print(f"   - debug_*.jpg (intermediate steps)")
            # WHY: Tell user where to find output files
        else:  # WHY: Detection failed
            print("\n❌ Detection failed. Try adjusting parameters:")
            print("   --min-radius 5 --max-radius 50")
            print("   --debug (to see intermediate images)")
            # WHY: Suggest troubleshooting steps

    except Exception as e:  # WHY: Catch any unexpected errors
        print(f"\n❌ Error: {e}")  # WHY: Show error message
        import traceback

        traceback.print_exc()  # WHY: Print full stack trace for debugging
        sys.exit(1)  # WHY: Exit with error code 1 (indicates failure to OS)


# Script entry point
if __name__ == "__main__":
    # WHY: Only run main() if script is executed directly (not imported as module)
    #      This allows code reuse - other scripts can import BubbleDetector class
    #      without running main()
    main()
