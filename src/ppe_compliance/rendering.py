"""Draws worker boxes and status labels; full evidence is in the JSON report."""


def confidence_label(value):
    """Model confidence, never an invented compliance/safety probability."""
    import math

    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or not 0 <= value <= 1):
        return '--'
    return f'{value:.0%}'


def worker_scores(worker):
    return (confidence_label(worker.get('person_confidence')),
            confidence_label(worker['helmet'].get('confidence')),
            confidence_label(worker['vest'].get('confidence')))


def worker_badge(worker, show_scores=True):
    short = {"PPE detected": "PPE", "potential violation": "Check", "review required": "Review"}
    label = short[worker['status']]
    if worker['status'] == 'potential violation':
        missing = [name for name in ('helmet', 'vest') if worker[name].get('state') == 'not_detected'
                   and worker[name].get('region_visible_source') == 'pose keypoints' and worker[name].get('region_visible')]
        if missing:
            label = 'NO ' + '+'.join(name.upper() for name in missing)
    text = f"{worker['worker_id']}  {label}"
    if show_scores:
        person, helmet, vest = worker_scores(worker)
        text += f' | P{person} H{helmet} V{vest}'
    return text


def resize_frame(frame, size):
    """Area-reduce large, evenly divisible frames before the final pane resize.

    Integer area reduction avoids the expensive arbitrary-ratio 4K filter while
    retaining area filtering. Callers choose whether this is display or analysis.
    """
    import cv2

    height, width = frame.shape[:2]
    factor = 1
    while (width % (factor*2) == 0 and height % (factor*2) == 0 and
           width//(factor*2) >= size[0] and height//(factor*2) >= size[1]):
        factor *= 2
    if factor > 1:
        frame = cv2.resize(frame, (width//factor, height//factor), interpolation=cv2.INTER_AREA)
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def draw_assessment(frame, assessment, detections, *, detail=False, show_scores=True, fit=None):
    """Scale report coordinates to the rendered frame without mutating evidence."""
    import cv2

    source_height, source_width = frame.shape[:2]
    ratio = min(1., fit[0]/source_width, fit[1]/source_height) if fit else 1.
    image = (resize_frame(frame, (max(1, round(source_width*ratio)), max(1, round(source_height*ratio))))
             if ratio < 1 else frame.copy())
    height, width = image.shape[:2]
    coordinate_width = assessment.get('image_width', source_width)
    coordinate_height = assessment.get('image_height', source_height)

    def display_box(box):
        return [round(value*(width/coordinate_width if i % 2 == 0 else height/coordinate_height))
                for i, value in enumerate(box)]

    longest = max(width, height)
    # Thick, solid boxes stay visible on phone photos and when the frame is shrunk.
    scale = max(.45, min(1.3, longest / 1100))
    stroke = max(2, round(longest / 320))
    weight = max(1, round(scale * 2))
    # BGR status colours: green, red, amber.
    colors = {"PPE detected": (60, 175, 40), "potential violation": (40, 40, 220),
              "review required": (0, 170, 255)}
    text_colors = {"PPE detected": (255, 255, 255), "potential violation": (255, 255, 255),
                   "review required": (20, 20, 20)}
    occupied = []
    if detail:
        for detection in detections:
            if detection["class_name"].casefold() in {"helmet", "vest"}:
                left, top, right, bottom = display_box(detection["bbox_xyxy"])
                cv2.rectangle(image, (left, top), (right, bottom), (255, 200, 0), max(1, stroke//2), cv2.LINE_AA)
                label = detection['class_name'].capitalize()
                if show_scores:
                    label += ' ' + confidence_label(detection.get('confidence'))
                cv2.putText(image, label, (max(0, left), max(12, top-4)),
                            cv2.FONT_HERSHEY_SIMPLEX, scale*.7, (255, 200, 0), weight, cv2.LINE_AA)
    for worker in assessment["workers"]:
        left, top, right, bottom = display_box(worker["bbox_xyxy"])
        left, right = max(0, min(width-1, left)), max(0, min(width-1, right))
        top, bottom = max(0, min(height-1, top)), max(0, min(height-1, bottom))
        if right <= left or bottom <= top:
            continue
        color = colors[worker["status"]]
        cv2.rectangle(image, (left, top), (right, bottom), color, stroke, cv2.LINE_AA)
        text = worker_badge(worker, show_scores)
        if detail:
            text += f" | H: {worker['helmet']['state']} V: {worker['vest']['state']}"
        while text and cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)[0][0] > width-10:
            text = text[:-1]
        (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, weight)
        bw, bh = min(width, tw+12), min(height, th+baseline+10)
        x = max(0, min(left, width-bw))
        chosen = None
        for proposed in (top-bh, top+stroke, bottom-bh-stroke, bottom+1):
            y = max(0, min(proposed, height-bh))
            box = (x, y, x+bw, y+bh)
            if not any(box[0] < b[2]+2 and box[2]+2 > b[0] and
                       box[1] < b[3]+2 and box[3]+2 > b[1] for b in occupied):
                chosen = box
                break
        # Dense crowds keep their boxes instead of stacking unreadable labels.
        if chosen is None:
            continue
        occupied.append(chosen)
        x, y = chosen[:2]
        cv2.rectangle(image, (x, y), (x+bw-1, y+bh-1), color, -1)
        cv2.putText(image, text, (x+6, y+th+4), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, text_colors[worker["status"]], weight, cv2.LINE_AA)
    return image
