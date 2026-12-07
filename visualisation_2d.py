
import numpy as np
import pygame
from benchmarks import rastrigin, rosenbrock
from pso_regret import RegretMatchingPSO


MODE_NAMES = {
    0: "0: Scout",
    1: "1: Closer",
    2: "2: Follower",
    3: "3: Diverger",
}

MODE_COLORS = {
    0: (27, 158, 119),   # Vert émeraude
    1: (138, 112, 214),  # Violet doux
    2: (239, 71, 142),   # Rose vif
    3: (245, 185, 25),   # Jaune/Or
}

MODE_PARAMS = {
    0: (0.85, 1.2, 1.0),
    1: (0.55, 2.0, 1.0),
    2: (0.60, 1.0, 2.0),
    3: (0.70, 1.5, 1.5),
}


def _compute_single_mode_step(
    x: np.ndarray,
    v: np.ndarray,
    p_best_x: np.ndarray,
    g_best_x: np.ndarray,
    mode: int,
    low: float,
    high: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Calcule la position candidate si toutes les particules jouaient `mode`."""
    n_particles, dim = x.shape
    span = high - low
    r1 = rng.random((n_particles, dim))
    r2 = rng.random((n_particles, dim))
    w, c1, c2 = MODE_PARAMS[mode]

    cog = c1 * r1 * (p_best_x - x)
    soc = c2 * r2 * (g_best_x - x)
    new_v = w * v + cog + soc
    new_x = x + new_v

    if mode == 3:
        kick = rng.normal(0.0, 0.08 * span, size=(n_particles, dim))
        new_x = x + kick

    return np.clip(new_x, low, high)


def _initial_balanced_modes(n_particles: int, rng: np.random.Generator) -> np.ndarray:
    """Répartit équitablement les 4 modes au tour 0 (~25 % chacun)."""
    base = np.arange(n_particles, dtype=int) % 4
    rng.shuffle(base)
    return base


def simulate_run(func, bounds, dim=10, n_particles=30, n_iters=100, min_prob=0.05, seed=42):
    """Pré-calcule l'historique complet en dimension `dim` (projetée sur (x1, x2) pour l'affichage 2D)."""
    model = RegretMatchingPSO(
        func=func,
        dim=dim,
        bounds=bounds,
        n_particles=n_particles,
        min_prob=min_prob,
        seed=seed,
    )
    low, high = float(bounds[0]), float(bounds[1])

    snap = {
        "x": model.x.copy(),
        "p_best_x": model.p_best_x.copy(),
        "g_best_x": model.g_best_x.copy(),
        "g_best_fit": float(model.g_best_fit),
        "modes": _initial_balanced_modes(n_particles, model.rng),
        "probs": model.rm.get_probabilities().copy(),
        "regrets": model.rm.cum_regrets.copy(),
    }
    frames = [snap]

    for _ in range(n_iters):
        prev_fit = model.fitness.copy()
        modes, probs = model.rm.select_strategies()
        modes = np.asarray(modes, dtype=int)

        cand_x = [
            _compute_single_mode_step(
                model.x, model.v, model.p_best_x, model.g_best_x, m, low, high, model.rng
            )
            for m in range(4)
        ]
        cand_fit = np.column_stack([np.apply_along_axis(func, 1, cx) for cx in cand_x])

        new_x = np.empty_like(model.x)
        new_fit = np.empty_like(model.fitness)
        for i in range(n_particles):
            m_i = int(modes[i])
            new_x[i] = cand_x[m_i][i]
            new_fit[i] = cand_fit[i, m_i]

        realized_gains = model.rm.normalize_reward(prev_fit, new_fit)
        cf_gains = np.column_stack(
            [model.rm.normalize_reward(prev_fit, cand_fit[:, m]) for m in range(4)]
        )
        model.rm.update_regrets(modes, realized_gains, cf_gains)

        model.x = new_x
        model.fitness = new_fit

        improved = model.fitness < model.p_best_fit
        model.p_best_x[improved] = model.x[improved]
        model.p_best_fit[improved] = model.fitness[improved]

        best_idx = int(np.argmin(model.p_best_fit))
        if model.p_best_fit[best_idx] < model.g_best_fit:
            model.g_best_fit = float(model.p_best_fit[best_idx])
            model.g_best_x = model.p_best_x[best_idx].copy()

        frames.append(
            {
                "x": model.x.copy(),
                "p_best_x": model.p_best_x.copy(),
                "g_best_x": model.g_best_x.copy(),
                "g_best_fit": float(model.g_best_fit),
                "modes": modes.copy(),
                "probs": probs.copy(),
                "regrets": model.rm.cum_regrets.copy(),
            }
        )

    return frames


def build_heatmap_surface(func, bounds, size_px, dim=10):
    """Génère une tranche 2D (x1, x2, 0, ..., 0) du paysage d'optimisation."""
    low, high = float(bounds[0]), float(bounds[1])
    grid_n = 140
    xs = np.linspace(low, high, grid_n)
    ys = np.linspace(low, high, grid_n)
    X, Y = np.meshgrid(xs, ys)
    Z = np.zeros_like(X)
    vec = np.zeros(dim, dtype=np.float64)
    for r in range(grid_n):
        for c in range(grid_n):
            vec[0] = X[r, c]
            vec[1] = Y[r, c]
            Z[r, c] = func(vec)

    z_log = np.log1p(np.maximum(0.0, Z - np.min(Z)))
    z_norm = z_log / (np.max(z_log) + 1e-9)

    r_ch = (22 + 95 * (1.0 - z_norm)).astype(np.uint8)
    g_ch = (28 + 115 * (1.0 - z_norm)).astype(np.uint8)
    b_ch = (42 + 135 * (1.0 - z_norm)).astype(np.uint8)
    rgb = np.stack([r_ch, g_ch, b_ch], axis=-1)

    surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
    return pygame.transform.smoothscale(surf, (size_px, size_px))


class Button:
    def __init__(self, rect, label, active=False, danger=False):
        self.rect = pygame.Rect(rect)
        self.label = label
        self.active = active
        self.danger = danger

    def draw(self, screen, font, hover=False):
        if self.danger:
            bg = (195, 52, 64) if hover else (145, 38, 48)
        elif self.active:
            bg = (58, 134, 255)
        elif hover:
            bg = (68, 76, 94)
        else:
            bg = (45, 51, 65)
        pygame.draw.rect(screen, bg, self.rect, border_radius=6)
        pygame.draw.rect(screen, (110, 122, 148), self.rect, width=1, border_radius=6)
        txt = font.render(self.label, True, (240, 244, 250))
        screen.blit(txt, txt.get_rect(center=self.rect.center))


def _compute_layout(win_w: int, win_h: int):
    """Calcule dynamiquement les dimensions de la carte et du panneau selon la taille de la fenêtre."""
    margin = 20
    top_bar_h = 34
    controls_h = 78

    avail_h = max(280, win_h - margin * 2 - top_bar_h - controls_h)
    avail_for_map_w = max(280, int(win_w * 0.52) - margin * 2)
    map_size = min(avail_h, avail_for_map_w)

    map_x = margin
    map_y = margin + top_bar_h

    panel_x = map_x + map_size + margin
    panel_w = max(320, win_w - panel_x - margin)
    panel_h = max(300, win_h - map_y - margin)

    return {
        "margin": margin,
        "top_bar_h": top_bar_h,
        "map_x": map_x,
        "map_y": map_y,
        "map_size": map_size,
        "panel_x": panel_x,
        "panel_y": map_y,
        "panel_w": panel_w,
        "panel_h": panel_h,
    }


def run_pygame_studio(dim: int = 10):
    pygame.init()
    base_w, base_h = 1220, 760
    is_fullscreen = False
    is_maximized = False
    restored_size = (base_w, base_h)
    size_before_fullscreen = (base_w, base_h)
    maximized_before_fullscreen = False

    screen = pygame.display.set_mode((base_w, base_h), pygame.RESIZABLE)
    pygame.display.set_caption(f"RM-PSO Studio Interactif (dim={dim})")
    clock = pygame.time.Clock()

    font = pygame.font.SysFont("segoeui", 15)
    font_bold = pygame.font.SysFont("segoeui", 16, bold=True)
    font_small = pygame.font.SysFont("segoeui", 13)

    scenarios = {
        "rastrigin": (f"Rastrigin {dim}D", rastrigin, (-5.12, 5.12), (0.0, 0.0)),
        "rosenbrock": (f"Rosenbrock {dim}D", rosenbrock, (-2.5, 2.5), (1.0, 1.0)),
    }
    current_key = "rastrigin"
    n_particles = 30
    n_iters = 100
    seed = 42

    frames = []
    heatmap = None
    cached_map_size = None
    frame_idx = 0

    def ensure_heatmap(map_size: int):
        nonlocal heatmap, cached_map_size
        _, fn, bnds, _ = scenarios[current_key]
        if heatmap is None or cached_map_size != map_size:
            heatmap = build_heatmap_surface(fn, bnds, map_size, dim=dim)
            cached_map_size = map_size

    def load_scenario(key: str, map_size: int = 600):
        nonlocal current_key, frames, heatmap, cached_map_size, frame_idx
        current_key = key
        _, fn, bnds, _ = scenarios[key]
        frames = simulate_run(fn, bnds, dim=dim, n_particles=n_particles, n_iters=n_iters, seed=seed)
        heatmap = build_heatmap_surface(fn, bnds, map_size, dim=dim)
        cached_map_size = map_size
        frame_idx = 0

    load_scenario("rastrigin", 600)

    paused = False
    fps = 12
    selected_particle = 0
    mode_filter = None
    show_trails = True
    show_vectors = True
    dragging_bar = False

    def apply_window_mode(fullscreen: bool, maximized: bool, size: tuple[int, int]):
        nonlocal screen, is_fullscreen, is_maximized, restored_size
        if fullscreen:
            screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
            is_fullscreen = True
            is_maximized = maximized
        else:
            w, h = max(860, size[0]), max(600, size[1])
            if not maximized:
                restored_size = (w, h)
            screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
            is_fullscreen = False
            is_maximized = maximized

    def toggle_fullscreen():
        nonlocal size_before_fullscreen, maximized_before_fullscreen
        if is_fullscreen:
            if maximized_before_fullscreen:
                apply_window_mode(False, True, size_before_fullscreen)
            else:
                apply_window_mode(False, False, size_before_fullscreen)
        else:
            size_before_fullscreen = screen.get_size()
            maximized_before_fullscreen = is_maximized
            apply_window_mode(True, is_maximized, size_before_fullscreen)

    running = True
    while running:
        win_w, win_h = screen.get_size()
        layout = _compute_layout(win_w, win_h)
        ensure_heatmap(layout["map_size"])

        mouse_pos = pygame.mouse.get_pos()
        hover = pygame.mouse.get_focused()
        top_y = 6

        bar_rect = pygame.Rect(
            layout["map_x"],
            layout["map_y"] + layout["map_size"] + 12,
            layout["map_size"],
            12,
        )
        ctrl_y = bar_rect.bottom + 10
        ctrl_w = layout["map_size"]

        widths = [82, 62, 62, 68, 84, 84, 84]
        gap = max(4, (ctrl_w - sum(widths)) // (len(widths) - 1))
        cx = layout["map_x"]
        btn_play = Button((cx, ctrl_y, widths[0], 32), "Play" if paused else "Pause")
        cx += widths[0] + gap
        btn_prev = Button((cx, ctrl_y, widths[1], 32), "< Tour")
        cx += widths[1] + gap
        btn_next = Button((cx, ctrl_y, widths[2], 32), "Tour >")
        cx += widths[2] + gap
        btn_reset = Button((cx, ctrl_y, widths[3], 32), "Reset")
        cx += widths[3] + gap
        btn_trail = Button((cx, ctrl_y, widths[4], 32), "Traînée", active=show_trails)
        cx += widths[4] + gap
        btn_vec = Button((cx, ctrl_y, widths[5], 32), "Vecteurs", active=show_vectors)
        cx += widths[5] + gap
        btn_func = Button(
            (cx, ctrl_y, widths[6], 32),
            "Rastrigin" if current_key == "rosenbrock" else "Rosenbr.",
        )
        control_buttons = [btn_play, btn_prev, btn_next, btn_reset, btn_trail, btn_vec, btn_func]

        px_pad = layout["panel_x"] + 14
        inner_w = max(240, layout["panel_w"] - 28)
        mode_btn_y0 = layout["panel_y"] + 102
        mode_filter_buttons = []
        half_w = (inner_w - 10) // 2
        for m in range(4):
            mx = px_pad + (m % 2) * (half_w + 10)
            my = mode_btn_y0 + (m // 2) * 34
            mode_filter_buttons.append((m, Button((mx, my, half_w, 28), MODE_NAMES[m], active=(mode_filter == m))))
        btn_all_modes = Button(
            (px_pad, mode_btn_y0 + 68, inner_w, 26),
            "Tous les modes (Pas de filtre)",
            active=(mode_filter is None),
        )

        def to_px(pt, bounds):
            low, high = bounds
            m_sz = layout["map_size"]
            px = layout["map_x"] + ((pt[0] - low) / (high - low)) * m_sz
            py = layout["map_y"] + (1.0 - (pt[1] - low) / (high - low)) * m_sz
            return int(px), int(py)

        def from_px(mx_pos, my_pos, bounds):
            low, high = bounds
            m_sz = layout["map_size"]
            wx = low + ((mx_pos - layout["map_x"]) / m_sz) * (high - low)
            wy = low + (1.0 - (my_pos - layout["map_y"]) / m_sz) * (high - low)
            return np.array([wx, wy])

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

            elif event.type == pygame.VIDEORESIZE and not is_fullscreen:
                is_maximized = False
                apply_window_mode(False, False, (event.w, event.h))

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE and is_fullscreen:
                    toggle_fullscreen()
                elif event.key == pygame.K_F11:
                    toggle_fullscreen()
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RIGHT:
                    paused = True
                    frame_idx = min(len(frames) - 1, frame_idx + 1)
                elif event.key == pygame.K_LEFT:
                    paused = True
                    frame_idx = max(0, frame_idx - 1)
                elif event.key == pygame.K_r:
                    frame_idx = 0
                elif event.key == pygame.K_TAB:
                    selected_particle = (selected_particle + 1) % n_particles
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    fps = min(40, fps + 3)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    fps = max(2, fps - 3)

            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                mx, my = event.pos
                if bar_rect.collidepoint(mx, my):
                    dragging_bar = True
                    paused = True
                    ratio = np.clip((mx - bar_rect.x) / max(1, bar_rect.width), 0.0, 1.0)
                    frame_idx = int(round(ratio * (len(frames) - 1)))
                elif btn_play.rect.collidepoint(mx, my):
                    paused = not paused
                elif btn_prev.rect.collidepoint(mx, my):
                    paused = True
                    frame_idx = max(0, frame_idx - 1)
                elif btn_next.rect.collidepoint(mx, my):
                    paused = True
                    frame_idx = min(len(frames) - 1, frame_idx + 1)
                elif btn_reset.rect.collidepoint(mx, my):
                    frame_idx = 0
                elif btn_trail.rect.collidepoint(mx, my):
                    show_trails = not show_trails
                elif btn_vec.rect.collidepoint(mx, my):
                    show_vectors = not show_vectors
                elif btn_func.rect.collidepoint(mx, my):
                    next_key = "rosenbrock" if current_key == "rastrigin" else "rastrigin"
                    load_scenario(next_key, layout["map_size"])
                elif btn_all_modes.rect.collidepoint(mx, my):
                    mode_filter = None
                else:
                    clicked_mode = False
                    for m_id, b in mode_filter_buttons:
                        if b.rect.collidepoint(mx, my):
                            mode_filter = m_id
                            clicked_mode = True
                            break

                    map_rect = pygame.Rect(layout["map_x"], layout["map_y"], layout["map_size"], layout["map_size"])
                    if not clicked_mode and map_rect.collidepoint(mx, my):
                        _, _, bnds, _ = scenarios[current_key]
                        click_w = from_px(mx, my, bnds)
                        dists = np.linalg.norm(frames[frame_idx]["x"][:, :2] - click_w, axis=1)
                        selected_particle = int(np.argmin(dists))

            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_bar = False

            elif event.type == pygame.MOUSEMOTION and dragging_bar:
                mx = event.pos[0]
                ratio = np.clip((mx - bar_rect.x) / max(1, bar_rect.width), 0.0, 1.0)
                frame_idx = int(round(ratio * (len(frames) - 1)))

        if not paused:
            if frame_idx < len(frames) - 1:
                frame_idx += 1
            else:
                paused = True

        screen.fill((22, 26, 34))

        screen.blit(
            font_bold.render(f"RM-PSO Studio Interactif (dim={dim})", True, (235, 240, 250)),
            (layout["map_x"], top_y + 4),
        )

        title_s, _, bounds, opt = scenarios[current_key]
        cur = frames[frame_idx]
        m_sz = layout["map_size"]

        screen.blit(heatmap, (layout["map_x"], layout["map_y"]))
        pygame.draw.rect(
            screen,
            (95, 108, 136),
            (layout["map_x"], layout["map_y"], m_sz, m_sz),
            width=2,
            border_radius=4,
        )

        if show_trails and frame_idx > 0:
            trail_pts = [
                to_px(frames[t]["x"][selected_particle, :2], bounds)
                for t in range(max(0, frame_idx - 25), frame_idx + 1)
            ]
            if len(trail_pts) >= 2:
                pygame.draw.lines(screen, (255, 255, 255), False, trail_pts, 2)

        ox, oy = to_px(opt, bounds)
        pygame.draw.circle(screen, (0, 230, 255), (ox, oy), 9, width=2)
        pygame.draw.circle(screen, (0, 230, 255), (ox, oy), 3)

        gx, gy = to_px(cur["g_best_x"][:2], bounds)
        pygame.draw.line(screen, (255, 70, 70), (gx - 7, gy - 7), (gx + 7, gy + 7), 3)
        pygame.draw.line(screen, (255, 70, 70), (gx - 7, gy + 7), (gx + 7, gy - 7), 3)

        for i in range(n_particles):
            m_i = int(cur["modes"][i])
            px, py = to_px(cur["x"][i, :2], bounds)
            col = MODE_COLORS[m_i]

            if mode_filter is not None and m_i != mode_filter:
                pygame.draw.circle(screen, (90, 96, 110), (px, py), 4)
                continue

            radius = 8 if i == selected_particle else 6
            pygame.draw.circle(screen, col, (px, py), radius)
            pygame.draw.circle(screen, (15, 18, 24), (px, py), radius, width=1)

            if i == selected_particle:
                pygame.draw.circle(screen, (255, 255, 255), (px, py), radius + 4, width=2)
                if show_vectors:
                    pbx, pby = to_px(cur["p_best_x"][i, :2], bounds)
                    pygame.draw.line(screen, (138, 112, 214), (px, py), (pbx, pby), 2)
                    pygame.draw.line(screen, (239, 71, 142), (px, py), (gx, gy), 2)

        pygame.draw.rect(screen, (42, 48, 62), bar_rect, border_radius=6)
        progress = frame_idx / max(1, len(frames) - 1)
        fill_w = int(progress * bar_rect.width)
        pygame.draw.rect(screen, (58, 134, 255), (bar_rect.x, bar_rect.y, fill_w, bar_rect.height), border_radius=6)
        pygame.draw.circle(screen, (240, 244, 250), (bar_rect.x + fill_w, bar_rect.centery), 7)

        for b in control_buttons:
            b.draw(screen, font_small, hover=hover and b.rect.collidepoint(mouse_pos))

        pygame.draw.rect(
            screen,
            (31, 36, 46),
            (layout["panel_x"], layout["panel_y"], layout["panel_w"], layout["panel_h"]),
            border_radius=8,
        )
        pygame.draw.rect(
            screen,
            (72, 82, 104),
            (layout["panel_x"], layout["panel_y"], layout["panel_w"], layout["panel_h"]),
            width=1,
            border_radius=8,
        )

        y_cur = layout["panel_y"] + 12
        screen.blit(
            font_bold.render(f"{title_s} — Tour {frame_idx}/{n_iters}", True, (245, 248, 255)),
            (px_pad, y_cur),
        )
        y_cur += 22
        screen.blit(
            font.render(f"Meilleur g_best : {cur['g_best_fit']:.4f}   |   Vitesse : {fps} FPS", True, (180, 225, 195)),
            (px_pad, y_cur),
        )
        y_cur += 22
        screen.blit(
            font_small.render("Clic carte ou [Tab] particule • [Espace] Pause • [F11] Plein écran", True, (150, 160, 180)),
            (px_pad, y_cur),
        )

        y_cur += 24
        screen.blit(font_bold.render("Filtrer par mode :", True, (230, 235, 245)), (px_pad, y_cur))
        for _, b in mode_filter_buttons:
            b.draw(screen, font_small, hover=hover and b.rect.collidepoint(mouse_pos))
        btn_all_modes.draw(screen, font_small, hover=hover and btn_all_modes.rect.collidepoint(mouse_pos))

        y_cur = mode_btn_y0 + 106
        screen.blit(font_bold.render("Répartition des modes au tour courant :", True, (230, 235, 245)), (px_pad, y_cur))
        y_cur += 22
        counts = np.bincount(cur["modes"], minlength=4) / n_particles
        for m in range(4):
            pct = counts[m] * 100.0
            screen.blit(font_small.render(f"{MODE_NAMES[m]} : {pct:4.1f}%", True, (220, 225, 235)), (px_pad, y_cur))
            bar_w = max(80, inner_w - 135)
            bar_bg = pygame.Rect(px_pad + 132, y_cur + 2, bar_w, 13)
            pygame.draw.rect(screen, (50, 58, 74), bar_bg, border_radius=4)
            pygame.draw.rect(
                screen,
                MODE_COLORS[m],
                (bar_bg.x, bar_bg.y, int(bar_bg.width * counts[m]), bar_bg.height),
                border_radius=4,
            )
            y_cur += 22

        y_cur += 8
        sel_m = int(cur["modes"][selected_particle])
        screen.blit(
            font_bold.render(f"Particule #{selected_particle} — Mode actif : {MODE_NAMES[sel_m]}", True, MODE_COLORS[sel_m]),
            (px_pad, y_cur),
        )
        y_cur += 22
        sel_probs = cur["probs"][selected_particle]
        sel_reg = cur["regrets"][selected_particle]
        for m in range(4):
            line = f"  {MODE_NAMES[m]:12s} | Prob: {sel_probs[m]*100:4.1f}% | Regret: {sel_reg[m]:6.2f}"
            screen.blit(font_small.render(line, True, (205, 212, 224)), (px_pad, y_cur))
            y_cur += 19

        y_cur += 8
        chart_h = max(75, min(115, layout["panel_y"] + layout["panel_h"] - y_cur - 12))
        chart_rect = pygame.Rect(px_pad, y_cur, inner_w, chart_h)
        pygame.draw.rect(screen, (22, 26, 34), chart_rect, border_radius=6)
        pygame.draw.rect(screen, (68, 78, 98), chart_rect, width=1, border_radius=6)

        fits = np.array([f["g_best_fit"] for f in frames], dtype=float)
        f_min, f_max = float(np.min(fits)), float(np.max(fits))
        span_f = max(1e-6, f_max - f_min)
        pts_chart = []
        for idx_f, val_f in enumerate(fits):
            cx = chart_rect.x + 8 + (idx_f / max(1, len(frames) - 1)) * (chart_rect.width - 16)
            cy = chart_rect.bottom - 10 - ((val_f - f_min) / span_f) * (chart_rect.height - 20)
            pts_chart.append((int(cx), int(cy)))

        if len(pts_chart) >= 2:
            pygame.draw.lines(screen, (90, 175, 255), False, pts_chart, 2)
        if frame_idx < len(pts_chart):
            pygame.draw.circle(screen, (255, 90, 90), pts_chart[frame_idx], 5)

        pygame.display.flip()
        clock.tick(fps)

    pygame.quit()


if __name__ == "__main__":
    run_pygame_studio(dim=10)

