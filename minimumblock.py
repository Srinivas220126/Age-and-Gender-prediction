from collections import deque

def read_input():
    lines = [line.strip() for line in open(0).read().splitlines() if line.strip()]
    
    n = int(lines[0])
    idx = 1
    
    # Read shuffled list
    if lines[idx].lower() == "shuffled":
        idx += 1
    shuffled = lines[idx:idx + n]
    idx += n

    # Read original list
    if lines[idx].lower() == "original":
        idx += 1
    original = lines[idx:idx + n]
    
    return n, shuffled, original


def generate_moves(state):
    n = len(state)
    for i in range(n):
        for j in range(i, n):
            segment = state[i:j + 1]
            remaining = state[:i] + state[j + 1:]
            for k in range(len(remaining) + 1):
                if k == i:  # no change
                    continue
                yield tuple(remaining[:k] + segment + remaining[k:])


def min_operations(start, goal):
    if start == goal:
        return 0

    queue_a, queue_b = deque([start]), deque([goal])
    dist_a, dist_b = {start: 0}, {goal: 0}

    while queue_a and queue_b:
        # Expand smaller side for efficiency
        if len(queue_a) <= len(queue_b):
            current = queue_a.popleft()
            for new_state in generate_moves(current):
                if new_state in dist_a:
                    continue
                dist_a[new_state] = dist_a[current] + 1
                if new_state in dist_b:
                    return dist_a[new_state] + dist_b[new_state]
                queue_a.append(new_state)
        else:
            current = queue_b.popleft()
            for new_state in generate_moves(current):
                if new_state in dist_b:
                    continue
                dist_b[new_state] = dist_b[current] + 1
                if new_state in dist_a:
                    return dist_a[new_state] + dist_b[new_state]
                queue_b.append(new_state)

    return -1  # Should never happen


def main():
    n, shuffled, original = read_input()
    start, goal = tuple(shuffled), tuple(original)
    print(min_operations(start, goal))


if __name__ == "__main__":
    main()
