from collections import Counter

BOOST = 8        # cộng mỗi lần YOLO thấy, khi xe còn mới
MAX_LIFE = 30    # xe đã chắc chắn được sống tối đa bấy nhiêu khung
GRACE = 30       # box đã ẩn vẫn nhớ ID thêm bấy nhiêu khung


def match_score(a, b):
    """Càng cao càng giống: so IoU, hoặc khoảng cách tâm khi xe chạy nhanh."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    if union > 0 and inter / union > 0.2:
        return 1 + inter / union
    dx = (a[0] + a[2] - b[0] - b[2]) / 2
    dy = (a[1] + a[3] - b[1] - b[3]) / 2
    width = max(a[2] - a[0], b[2] - b[0], 80)      # sàn 80 px cho biển xa
    return max(0, 1 - (dx*dx + dy*dy) ** 0.5 / width / 3)


class Track:
    def __init__(self, tid, box, frame):
        self.id, self.box, self.frame = tid, box, frame
        self.speed = [0.0] * 4          # pixel mỗi khung
        self.votes = Counter()
        self.life, self.hits = BOOST, 1

    def predict(self, frame):
        return [b + v * (frame - self.frame) for b, v in zip(self.box, self.speed)]

    def move(self, box, frame):
        new = [(n - o) / (frame - self.frame) for n, o in zip(box, self.box)]
        first = not any(self.speed)
        self.speed = new if first else [(a + b) / 2 for a, b in zip(self.speed, new)]
        self.box, self.frame = box, frame
        self.hits += 1
        if self.hits >= 3:
            self.life = MAX_LIFE                             # xe thật: nạp đầy
        else:
            self.life = min(self.life + BOOST, MAX_LIFE)

    def vote(self, text):
        if 7 <= len(text) <= 10:
            self.votes[text] += 1

    @property
    def plate(self):
        return self.votes.most_common(1)[0][0] if self.votes else "?"

    @property
    def count(self):
        return self.votes[self.plate]


class Tracker:
    def __init__(self):
        self.tracks, self.next_id = [], 1

    def update(self, boxes, frame):
        pairs = sorted(((match_score(t.predict(frame), b), i, j)
                        for i, t in enumerate(self.tracks)
                        for j, b in enumerate(boxes)), reverse=True)
        used, found = set(), {}
        for score, i, j in pairs:
            if score > 0 and i not in used and j not in found:
                used.add(i)
                found[j] = self.tracks[i]
        result = []
        for j, box in enumerate(boxes):
            if j in found:
                found[j].move(list(box), frame)
            else:
                found[j] = Track(self.next_id, list(box), frame)
                self.next_id += 1
                self.tracks.append(found[j])
            result.append(found[j])
        return result

    def tick(self):
        """Gọi đúng 1 lần cho mỗi khung hình."""
        for t in self.tracks:
            t.life -= 1
        self.tracks = [t for t in self.tracks if t.life > -GRACE]