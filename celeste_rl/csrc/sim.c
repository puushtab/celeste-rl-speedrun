/*
 * sim.c - fast, deterministic, batched simulator of a precision platformer
 * whose MOVEMENT MECHANICS follow the publicly documented physics of Celeste
 * (2018): 60 fps fixed step, integer-pixel actors with sub-pixel remainders,
 * run/jump/variable jump/coyote time/input buffering, 8-way dash with freeze
 * frames, super/hyper/wavedash, wall jumps, wall bounces, climbing + stamina,
 * springs, dash refill crystals, crumble blocks, directional spikes.
 *
 * Levels and graphics are original (see levels/).  This file is original
 * code written for this project; it re-implements the mechanics from public
 * documentation, it is not a copy of the game's source.
 *
 * Every environment is a fixed-size POD struct (Env) so Python can snapshot /
 * restore states with plain memory copies (used by Go-Explore, search and
 * backward-curriculum RL).
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* ------------------------------------------------------------------------ */
/* Constants (px, px/s, s) - documented Celeste movement values              */
/* ------------------------------------------------------------------------ */
#define DT 0.0166667f

#define MAX_FALL 160.f
#define GRAVITY 900.f
#define HALF_GRAV_THRESHOLD 40.f
#define FAST_MAX_FALL 240.f
#define FAST_MAX_ACCEL 300.f
#define MAX_RUN 90.f
#define RUN_ACCEL 1000.f
#define RUN_REDUCE 400.f
#define AIR_MULT 0.65f
#define DUCK_FRICTION 500.f
#define DUCK_CORRECT_CHECK 4
#define DUCK_CORRECT_SLIDE 50.f
#define DODGE_SLIDE_SPEED_MULT 1.2f
#define DUCK_SUPER_JUMP_X_MULT 1.25f
#define DUCK_SUPER_JUMP_Y_MULT 0.5f
#define JUMP_GRACE_TIME 0.1f
#define JUMP_SPEED (-105.f)
#define JUMP_H_BOOST 40.f
#define VAR_JUMP_TIME 0.2f
#define CEILING_VAR_JUMP_GRACE 0.05f
#define UPWARD_CORNER_CORRECTION 4
#define WALL_SPEED_RETENTION_TIME 0.06f
#define WALL_JUMP_CHECK_DIST 3
#define WALL_JUMP_FORCE_TIME 0.16f
#define WALL_JUMP_H_SPEED (MAX_RUN + JUMP_H_BOOST)
#define WALL_SLIDE_START_MAX 20.f
#define WALL_SLIDE_TIME 1.2f
#define SUPER_BOUNCE_VAR_JUMP_TIME 0.2f
#define SUPER_BOUNCE_SPEED (-185.f)
#define SUPER_JUMP_H 260.f
#define SUPER_WALL_JUMP_SPEED (-160.f)
#define SUPER_WALL_JUMP_VAR_TIME 0.25f
#define SUPER_WALL_JUMP_H (MAX_RUN + JUMP_H_BOOST * 2.f)
#define DASH_SPEED 240.f
#define END_DASH_SPEED 160.f
#define END_DASH_UP_MULT 0.75f
#define DASH_TIME 0.15f
#define DASH_COOLDOWN 0.2f
#define DASH_REFILL_COOLDOWN 0.1f
#define DASH_CORNER_CORRECTION 4
#define DASH_V_FLOOR_SNAP_DIST 3
#define DASH_ATTACK_TIME 0.3f
#define CLIMB_MAX_STAMINA 110.f
#define CLIMB_UP_COST (100.f / 2.2f)
#define CLIMB_STILL_COST (100.f / 10.f)
#define CLIMB_JUMP_COST (110.f / 4.f)
#define CLIMB_CHECK_DIST 2
#define CLIMB_UP_CHECK_DIST 2
#define CLIMB_NO_MOVE_TIME 0.1f
#define CLIMB_TIRED_THRESHOLD 20.f
#define CLIMB_UP_SPEED (-45.f)
#define CLIMB_DOWN_SPEED 80.f
#define CLIMB_SLIP_SPEED 30.f
#define CLIMB_ACCEL 900.f
#define CLIMB_GRAB_Y_MULT 0.2f
#define CLIMB_HOP_Y (-120.f)
#define CLIMB_HOP_X 100.f
#define CLIMB_HOP_FORCE_TIME 0.2f
#define CLIMB_JUMP_BOOST_TIME 0.2f
#define INPUT_BUFFER 0.08f
#define DASH_FREEZE 0.05f
#define REFILL_RESPAWN 2.5f
#define CRUMBLE_DELAY 0.6f   /* shake time before a crumble block falls away */
#define CRUMBLE_RESPAWN 2.0f

/* ------------------------------------------------------------------------ */
/* Tiles & world                                                             */
/* ------------------------------------------------------------------------ */
enum {
    T_EMPTY = 0, T_SOLID = 1, T_SPIKE_U = 2, T_SPIKE_D = 3, T_SPIKE_L = 4,
    T_SPIKE_R = 5, T_REFILL = 6, T_SPRING = 7, T_CRUMBLE = 8, T_EXIT = 9
};
enum { ST_NORMAL = 0, ST_CLIMB = 1, ST_DASH = 2 };

#define MAX_ROOMS 32
#define MAX_ENT 48
#define MAX_GROUPS 32
#define VIEW_W 15
#define VIEW_H 11
#define NCH 6
#define N_SCALARS 48
#define OBS_DIM (N_SCALARS + MAX_ROOMS + VIEW_W * VIEW_H * NCH)

typedef struct {
    int w, h;              /* tiles */
    int spawn_x, spawn_y;  /* bottom-center px */
    int tile_off;          /* into W.tiles / W.groups */
    int dist_off;          /* into W.dist, size (w*8) * (h*8+1) */
    int ent_off, n_ent;    /* into W.ent_* */
    int n_groups;
    float length;          /* distance from spawn to exit (px) */
    float suffix;          /* total length of later rooms */
} Room;

typedef struct {
    int n_rooms;
    Room rooms[MAX_ROOMS];
    uint8_t *tiles;   /* tile ids */
    int8_t *groups;   /* crumble group id per tile, -1 otherwise */
    float *dist;      /* per-room pixel distance fields */
    int *ent_type;    /* T_REFILL / T_SPRING */
    int *ent_x0, *ent_y0, *ent_x1, *ent_y1; /* hitbox px [x0,x1)x[y0,y1) */
    int transition_frames;  /* in-game frames charged per room transition */
    int death_frames;       /* in-game frames charged per death (eval only) */
    int freeze_counts;      /* 1: dash freeze frames count toward time */
} World;

static World W;

typedef struct {
    float prog_scale;     /* reward per pixel of progress */
    float time_penalty;   /* per frame */
    float room_bonus;
    float finish_bonus;
    float death_penalty;
    int max_ep_frames;    /* truncation (0 = none) */
    int respawn_on_death; /* 1: respawn in room (eval), 0: terminate */
} RewardCfg;

/* ------------------------------------------------------------------------ */
/* Env (POD, 4-byte fields only)                                             */
/* ------------------------------------------------------------------------ */
typedef struct {
    int32_t room;
    int32_t x, y;
    float rx, ry;
    float vx, vy;
    int32_t state;
    int32_t facing;
    int32_t dashes;
    float stamina;
    float max_fall;
    float jump_grace;
    float var_jump_timer;
    float var_jump_speed;
    int32_t auto_jump;
    float auto_jump_timer;
    int32_t force_move_x;
    float force_move_x_timer;
    float wall_slide_timer;
    int32_t wall_slide_dir;
    float wall_boost_timer;
    int32_t wall_boost_dir;
    float wall_speed_retention_timer;
    float wall_speed_retained;
    int32_t hop_wait_x;
    float hop_wait_x_speed;
    float climb_no_move_timer;
    int32_t last_climb_move;
    float dash_cooldown;
    float dash_refill_cooldown;
    float dash_attack_timer;
    int32_t dash_phase;        /* 0 none, 1 waiting for direction, 2 dashing */
    float dash_timer;          /* coroutine wait timer */
    float dash_dir_x, dash_dir_y;
    float before_dash_vx, before_dash_vy;
    int32_t dash_started_on_ground;
    int32_t ducking;
    int32_t on_ground;
    float jump_buffer, dash_buffer;
    int32_t prev_jump, prev_dash;
    int32_t jump_held, grab_held;
    int32_t in_mx, in_my;
    int32_t move_x;
    int32_t freeze;
    float aim_x, aim_y;
    /* bookkeeping */
    int32_t dead;
    int32_t done;
    int32_t room_frames;
    int32_t ep_frames;
    int32_t chapter_frames;
    int32_t deaths;
    int32_t rooms_cleared;
    float last_dist;
    int32_t spawn_x, spawn_y;  /* respawn point in current room */
    int32_t event;             /* bit flags of the last frame: 1 death, 2 room exit, 4 finish */
    int32_t dash_count;        /* dashes used (stats) */
    float dash_attack_timer_prev;
    int32_t exit_dir;
    float refill_timer[MAX_ENT];
    float crumble_timer[MAX_GROUPS];
    int32_t crumble_state[MAX_GROUPS];  /* 0 idle, 1 shaking, 2 gone */
} Env;

/* ------------------------------------------------------------------------ */
/* Helpers                                                                   */
/* ------------------------------------------------------------------------ */
static inline float approach(float v, float t, float m) {
    return v > t ? fmaxf(v - m, t) : fminf(v + m, t);
}
static inline int signf_(float v) { return (v > 0.f) - (v < 0.f); }
static inline int floordiv8(int v) { return v >= 0 ? v / 8 : -((-v + 7) / 8); }
static inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }

static inline uint8_t tile_at(const Room *r, int tx, int ty) {
    return W.tiles[r->tile_off + ty * r->w + tx];
}

/* solid test for one tile. bounds: 1 => outside left/right/top is solid */
static inline int solid_tile(const Env *e, const Room *r, int tx, int ty, int bounds) {
    if (tx < 0 || tx >= r->w || ty < 0) return bounds;
    if (ty >= r->h) return 0;
    uint8_t t = tile_at(r, tx, ty);
    if (t == T_SOLID) return 1;
    if (t == T_CRUMBLE) {
        int g = W.groups[r->tile_off + ty * r->w + tx];
        return e->crumble_state[g] != 2;
    }
    return 0;
}

static int collide_rect(const Env *e, const Room *r, int x0, int y0, int w, int h, int bounds) {
    int tx0 = floordiv8(x0), tx1 = floordiv8(x0 + w - 1);
    int ty0 = floordiv8(y0), ty1 = floordiv8(y0 + h - 1);
    for (int ty = ty0; ty <= ty1; ty++)
        for (int tx = tx0; tx <= tx1; tx++)
            if (solid_tile(e, r, tx, ty, bounds)) return 1;
    return 0;
}

static inline int hb_h(const Env *e) { return e->ducking ? 6 : 11; }
/* hurtbox (hazards & pickups): normal 8x9 at (-4,-11), duck 8x4 at (-4,-6) => [y-h, y-2) */
static inline void hurtbox(const Env *e, int *x0, int *y0, int *x1, int *y1) {
    *x0 = e->x - 4; *x1 = e->x + 4; *y0 = e->y - hb_h(e); *y1 = e->y - 2;
}

/* player hitbox (current) at position px,py collides with solids (incl bounds) */
static inline int collide_at(const Env *e, const Room *r, int px, int py) {
    int h = hb_h(e);
    return collide_rect(e, r, px - 4, py - h, 8, h, 1);
}
/* same but only real solids (no room bounds): used for wall jump / climb checks */
static inline int solid_at(const Env *e, const Room *r, int px, int py) {
    int h = hb_h(e);
    return collide_rect(e, r, px - 4, py - h, 8, h, 0);
}
static inline int can_unduck_at(const Env *e, const Room *r, int px, int py) {
    return !collide_rect(e, r, px - 4, py - 11, 8, 11, 1);
}
static inline int can_unduck(const Env *e, const Room *r) {
    return !e->ducking || can_unduck_at(e, r, e->x, e->y);
}

static inline float room_dist(const Room *r, int x, int y) {
    int pw = r->w * 8, ph = r->h * 8 + 1;
    if (x < 0) x = 0;
    if (x >= pw) x = pw - 1;
    if (y < 0) y = 0;
    if (y >= ph) y = ph - 1;
    return W.dist[r->dist_off + y * pw + x];
}
static inline float total_dist(const Env *e) {
    const Room *r = &W.rooms[e->room];
    return room_dist(r, e->x, e->y) + r->suffix;
}

/* ------------------------------------------------------------------------ */
/* Movement (actor with sub-pixel remainder)                                 */
/* ------------------------------------------------------------------------ */
static void on_collide_h(Env *e, const Room *r, int sign);
static void on_collide_v(Env *e, const Room *r, int sign);

static int move_h_exact(Env *e, const Room *r, int amount, int callback) {
    int sign = amount > 0 ? 1 : -1;
    while (amount != 0) {
        if (collide_at(e, r, e->x + sign, e->y)) {
            e->rx = 0.f;
            if (callback) on_collide_h(e, r, sign);
            return 1;
        }
        e->x += sign;
        amount -= sign;
    }
    return 0;
}
static int move_v_exact(Env *e, const Room *r, int amount, int callback) {
    int sign = amount > 0 ? 1 : -1;
    while (amount != 0) {
        if (collide_at(e, r, e->x, e->y + sign)) {
            e->ry = 0.f;
            if (callback) on_collide_v(e, r, sign);
            return 1;
        }
        e->y += sign;
        amount -= sign;
    }
    return 0;
}
static int move_h(Env *e, const Room *r, float amt, int callback) {
    e->rx += amt;
    int m = (int)rintf(e->rx); /* round half to even, like C# Math.Round */
    if (m != 0) {
        e->rx -= (float)m;
        return move_h_exact(e, r, m, callback);
    }
    return 0;
}
static int move_v(Env *e, const Room *r, float amt, int callback) {
    e->ry += amt;
    int m = (int)rintf(e->ry);
    if (m != 0) {
        e->ry -= (float)m;
        return move_v_exact(e, r, m, callback);
    }
    return 0;
}

static void on_collide_h(Env *e, const Room *r, int sign) {
    if (e->state == ST_DASH) {
        /* duck under a ledge while ground-dashing */
        if (e->on_ground) {
            int was = e->ducking;
            e->ducking = 1;
            if (!collide_at(e, r, e->x + sign, e->y)) return;
            e->ducking = was;
        }
        /* dash corner correction: nudge around a corner while dashing horizontally */
        if (e->vy == 0.f && e->vx != 0.f) {
            for (int i = 1; i <= DASH_CORNER_CORRECTION; i++) {
                for (int j = 1; j >= -1; j -= 2) {
                    if (!collide_at(e, r, e->x + sign, e->y + i * j)) {
                        move_v_exact(e, r, i * j, 0);
                        move_h_exact(e, r, sign, 0);
                        return;
                    }
                }
            }
        }
    }
    if (e->wall_speed_retention_timer <= 0.f) {
        e->wall_speed_retained = e->vx;
        e->wall_speed_retention_timer = WALL_SPEED_RETENTION_TIME;
    }
    e->vx = 0.f;
    e->dash_attack_timer = 0.f;
}

static void on_collide_v(Env *e, const Room *r, int sign) {
    e->dash_attack_timer = 0.f;
    if (sign > 0) {
        /* straight-down dash onto a ledge edge: slide off it (dash downward correction) */
        if (e->state == ST_DASH && !e->dash_started_on_ground && e->vy > 0.f && e->dash_dir_x == 0.f) {
            for (int i = 1; i <= DASH_CORNER_CORRECTION; i++) {
                for (int j = -1; j <= 1; j += 2) {
                    if (!collide_at(e, r, e->x + i * j, e->y + 1)) {
                        e->x += i * j;
                        e->y += 1;
                        return;
                    }
                }
            }
        }
        /* landing with a down-diagonal dash direction (in or after the dash): ducking slide.
           In the dash state this is a wavedash (jump -> hyper); after it, an "ultra". */
        if (e->dash_dir_x != 0.f && e->dash_dir_y > 0.f && e->vy > 0.f) {
            e->dash_dir_x = (float)signf_(e->dash_dir_x);
            e->dash_dir_y = 0.f;
            e->vy = 0.f;
            e->vx *= DODGE_SLIDE_SPEED_MULT;
            e->ducking = 1;
            return;
        }
    } else {
        /* ceiling: upward corner correction */
        int amount = (e->dash_attack_timer_prev > 0.f && fabsf(e->vx) < 0.01f) ? 5 : UPWARD_CORNER_CORRECTION;
        if (e->vx <= 0.01f) {
            for (int i = 1; i <= amount; i++)
                if (!collide_at(e, r, e->x - i, e->y - 1)) { e->x -= i; e->y -= 1; return; }
        }
        if (e->vx >= -0.01f) {
            for (int i = 1; i <= amount; i++)
                if (!collide_at(e, r, e->x + i, e->y - 1)) { e->x += i; e->y -= 1; return; }
        }
        if (e->var_jump_timer < VAR_JUMP_TIME - CEILING_VAR_JUMP_GRACE) e->var_jump_timer = 0.f;
    }
    e->vy = 0.f;
}

/* ------------------------------------------------------------------------ */
/* Checks                                                                    */
/* ------------------------------------------------------------------------ */
static inline int wall_jump_check(const Env *e, const Room *r, int dir) {
    return solid_at(e, r, e->x + dir * WALL_JUMP_CHECK_DIST, e->y);
}
static inline int climb_check(const Env *e, const Room *r, int dir, int yadd) {
    return solid_at(e, r, e->x + dir * CLIMB_CHECK_DIST, e->y + yadd);
}
static inline int point_solid(const Env *e, const Room *r, int px, int py) {
    return solid_tile(e, r, floordiv8(px), floordiv8(py), 0);
}
/* hands above the top of the wall? */
static int slip_check(const Env *e, const Room *r, int addy) {
    int top = e->y - hb_h(e);
    int ax = e->facing > 0 ? e->x + 4 : e->x - 4 - 1;
    int ay = top + 4 + addy;
    return !point_solid(e, r, ax, ay) && !point_solid(e, r, ax, ay - 4 + addy);
}
static int climb_hop_blocked_check(const Env *e, const Room *r) {
    (void)e; (void)r;
    return 0;
}
static inline int is_tired(const Env *e) { return e->stamina < CLIMB_TIRED_THRESHOLD; }

/* ------------------------------------------------------------------------ */
/* Actions                                                                   */
/* ------------------------------------------------------------------------ */
static void do_jump(Env *e) {
    e->jump_buffer = 0.f;
    e->jump_grace = 0.f;
    e->var_jump_timer = VAR_JUMP_TIME;
    e->auto_jump = 0;
    e->dash_attack_timer = 0.f;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->wall_boost_timer = 0.f;
    e->vx += JUMP_H_BOOST * (float)e->move_x;
    e->vy = JUMP_SPEED;
    e->var_jump_speed = e->vy;
}
static void do_super_jump(Env *e) {
    e->jump_buffer = 0.f;
    e->jump_grace = 0.f;
    e->var_jump_timer = VAR_JUMP_TIME;
    e->auto_jump = 0;
    e->dash_attack_timer = 0.f;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->wall_boost_timer = 0.f;
    e->vx = SUPER_JUMP_H * (float)e->facing;
    e->vy = JUMP_SPEED;
    if (e->ducking) {
        e->ducking = 0;
        e->vx *= DUCK_SUPER_JUMP_X_MULT;
        e->vy *= DUCK_SUPER_JUMP_Y_MULT;
    }
    e->var_jump_speed = e->vy;
}
static void do_wall_jump(Env *e, int dir) {
    e->ducking = 0;
    e->jump_buffer = 0.f;
    e->jump_grace = 0.f;
    e->var_jump_timer = VAR_JUMP_TIME;
    e->auto_jump = 0;
    e->dash_attack_timer = 0.f;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->wall_boost_timer = 0.f;
    if (e->move_x != 0) {
        e->force_move_x = dir;
        e->force_move_x_timer = WALL_JUMP_FORCE_TIME;
    }
    e->vx = WALL_JUMP_H_SPEED * (float)dir;
    e->vy = JUMP_SPEED;
    e->var_jump_speed = e->vy;
    e->facing = dir;
}
static void do_super_wall_jump(Env *e, int dir) {
    e->ducking = 0;
    e->jump_buffer = 0.f;
    e->jump_grace = 0.f;
    e->var_jump_timer = SUPER_WALL_JUMP_VAR_TIME;
    e->auto_jump = 0;
    e->dash_attack_timer = 0.f;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->wall_boost_timer = 0.f;
    e->vx = SUPER_WALL_JUMP_H * (float)dir;
    e->vy = SUPER_WALL_JUMP_SPEED;
    e->var_jump_speed = e->vy;
    e->facing = dir;
}
static void do_climb_jump(Env *e) {
    if (!e->on_ground) e->stamina -= CLIMB_JUMP_COST;
    do_jump(e);
    if (e->move_x == 0) {
        e->wall_boost_dir = -e->facing;
        e->wall_boost_timer = CLIMB_JUMP_BOOST_TIME;
    }
}
static void climb_hop(Env *e, const Room *r) {
    if (solid_at(e, r, e->x + e->facing, e->y)) {
        e->hop_wait_x = e->facing;
        e->hop_wait_x_speed = (float)e->facing * CLIMB_HOP_X;
    } else {
        e->hop_wait_x = 0;
        e->vx = (float)e->facing * CLIMB_HOP_X;
    }
    e->vy = fminf(e->vy, CLIMB_HOP_Y);
    e->force_move_x = 0;
    e->force_move_x_timer = CLIMB_HOP_FORCE_TIME;
}
static inline int can_dash(const Env *e) {
    return e->dash_buffer > 0.f && e->dash_cooldown <= 0.f && e->dashes > 0;
}

static void climb_begin(Env *e, const Room *r) {
    e->auto_jump = 0;
    e->vx = 0.f;
    e->vy *= CLIMB_GRAB_Y_MULT;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->climb_no_move_timer = CLIMB_NO_MOVE_TIME;
    e->wall_boost_timer = 0.f;
    e->last_climb_move = 0;
    for (int i = 0; i < CLIMB_CHECK_DIST; i++) {
        if (!collide_at(e, r, e->x + e->facing, e->y)) e->x += e->facing;
        else break;
    }
    e->state = ST_CLIMB;
}

static void dash_begin(Env *e, const Room *r) {
    e->dashes = e->dashes > 0 ? e->dashes - 1 : 0;
    e->dash_buffer = 0.f;
    e->dash_count++;
    e->dash_started_on_ground = e->on_ground;
    e->freeze = W.freeze_counts >= 0 ? (int)(DASH_FREEZE / DT + 0.5f) : 0; /* 3 frames */
    e->dash_cooldown = DASH_COOLDOWN;
    e->dash_refill_cooldown = DASH_REFILL_COOLDOWN;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->dash_attack_timer = DASH_ATTACK_TIME;
    e->before_dash_vx = e->vx;
    e->before_dash_vy = e->vy;
    e->vx = 0.f;
    e->vy = 0.f;
    e->dash_dir_x = 0.f;
    e->dash_dir_y = 0.f;
    if (!e->on_ground && e->ducking && can_unduck_at(e, r, e->x, e->y)) e->ducking = 0;
    e->dash_phase = 1;
    e->state = ST_DASH;
}

/* the dash "coroutine": called once per (unfrozen) frame while dashing */
static void dash_coroutine(Env *e, const Room *r) {
    if (e->dash_phase == 1) {
        float dx = e->aim_x, dy = e->aim_y;
        float nvx = dx * DASH_SPEED, nvy = dy * DASH_SPEED;
        if (signf_(e->before_dash_vx) == signf_(nvx) && fabsf(e->before_dash_vx) > fabsf(nvx))
            nvx = e->before_dash_vx;
        e->vx = nvx;
        e->vy = nvy;
        e->dash_dir_x = dx;
        e->dash_dir_y = dy;
        if (dx != 0.f) e->facing = signf_(dx);
        /* ground dash diagonally down: slide */
        if (e->on_ground && dx != 0.f && dy > 0.f && e->vy > 0.f) {
            e->dash_dir_x = (float)signf_(dx);
            e->dash_dir_y = 0.f;
            e->vy = 0.f;
            e->vx *= DODGE_SLIDE_SPEED_MULT;
            e->ducking = 1;
        }
        e->dash_timer = DASH_TIME;
        e->dash_phase = 2;
        (void)r;
        return;
    }
    if (e->dash_timer > 0.f) {
        e->dash_timer -= DT;
        return;
    }
    /* end of dash */
    e->auto_jump = 1;
    e->auto_jump_timer = 0.f;
    if (e->dash_dir_y <= 0.f) {
        e->vx = e->dash_dir_x * END_DASH_SPEED;
        e->vy = e->dash_dir_y * END_DASH_SPEED;
    }
    if (e->vy < 0.f) e->vy *= END_DASH_UP_MULT;
    e->dash_phase = 0;
    e->state = ST_NORMAL;
}

/* ------------------------------------------------------------------------ */
/* State updates                                                             */
/* ------------------------------------------------------------------------ */
static void normal_update(Env *e, const Room *r) {
    /* grab a wall */
    if (e->grab_held && !is_tired(e) && !e->ducking) {
        if (e->vy >= 0.f && signf_(e->vx) != -e->facing) {
            if (climb_check(e, r, e->facing, 0)) {
                e->ducking = 0;
                climb_begin(e, r);
                return;
            }
            if (e->in_my < 1) {
                for (int i = 1; i <= CLIMB_UP_CHECK_DIST; i++) {
                    if (!collide_at(e, r, e->x, e->y - i) && climb_check(e, r, e->facing, -i)) {
                        move_v_exact(e, r, -i, 0);
                        e->ducking = 0;
                        climb_begin(e, r);
                        return;
                    }
                }
            }
        }
    }
    /* dash */
    if (can_dash(e)) {
        dash_begin(e, r);
        return;
    }
    /* ducking */
    if (e->ducking) {
        if (e->on_ground && e->in_my != 1) {
            if (can_unduck_at(e, r, e->x, e->y)) e->ducking = 0;
            else if (e->vx == 0.f) {
                for (int i = DUCK_CORRECT_CHECK; i > 0; i--) {
                    if (can_unduck_at(e, r, e->x + i, e->y)) { move_h(e, r, DUCK_CORRECT_SLIDE * DT, 1); break; }
                    if (can_unduck_at(e, r, e->x - i, e->y)) { move_h(e, r, -DUCK_CORRECT_SLIDE * DT, 1); break; }
                }
            }
        }
    } else if (e->on_ground && e->in_my == 1 && e->vy >= 0.f) {
        e->ducking = 1;
    }
    /* running & friction */
    if (e->ducking && e->on_ground) {
        e->vx = approach(e->vx, 0.f, DUCK_FRICTION * DT);
    } else {
        float mult = e->on_ground ? 1.f : AIR_MULT;
        if (fabsf(e->vx) > MAX_RUN && signf_(e->vx) == e->move_x)
            e->vx = approach(e->vx, MAX_RUN * (float)e->move_x, RUN_REDUCE * mult * DT);
        else
            e->vx = approach(e->vx, MAX_RUN * (float)e->move_x, RUN_ACCEL * mult * DT);
    }
    /* vertical */
    if (e->in_my == 1 && e->vy >= MAX_FALL)
        e->max_fall = approach(e->max_fall, FAST_MAX_FALL, FAST_MAX_ACCEL * DT);
    else
        e->max_fall = approach(e->max_fall, MAX_FALL, FAST_MAX_ACCEL * DT);
    if (!e->on_ground) {
        float mx = e->max_fall;
        if ((e->move_x == e->facing || (e->move_x == 0 && e->grab_held)) && e->in_my != 1) {
            if (e->vy >= 0.f && e->wall_slide_timer > 0.f && solid_at(e, r, e->x + e->facing, e->y) &&
                can_unduck_at(e, r, e->x, e->y)) {
                e->ducking = 0;
                e->wall_slide_dir = e->facing;
            }
            if (e->wall_slide_dir != 0)
                mx = lerpf(MAX_FALL, WALL_SLIDE_START_MAX, e->wall_slide_timer / WALL_SLIDE_TIME);
        }
        float mult = (fabsf(e->vy) < HALF_GRAV_THRESHOLD && (e->jump_held || e->auto_jump)) ? 0.5f : 1.f;
        e->vy = approach(e->vy, mx, GRAVITY * mult * DT);
    }
    /* variable jump */
    if (e->var_jump_timer > 0.f) {
        if (e->auto_jump || e->jump_held) e->vy = fminf(e->vy, e->var_jump_speed);
        else e->var_jump_timer = 0.f;
    }
    /* jumping */
    if (e->jump_buffer > 0.f) {
        if (e->jump_grace > 0.f) {
            do_jump(e);
        } else if (can_unduck(e, r)) {
            if (wall_jump_check(e, r, 1)) {
                if (e->facing == 1 && e->grab_held && e->stamina > 0.f) do_climb_jump(e);
                else if (e->dash_attack_timer > 0.f && fabsf(e->dash_dir_x) <= 0.2f && e->dash_dir_y <= -0.75f)
                    do_super_wall_jump(e, -1);
                else do_wall_jump(e, -1);
            } else if (wall_jump_check(e, r, -1)) {
                if (e->facing == -1 && e->grab_held && e->stamina > 0.f) do_climb_jump(e);
                else if (e->dash_attack_timer > 0.f && fabsf(e->dash_dir_x) <= 0.2f && e->dash_dir_y <= -0.75f)
                    do_super_wall_jump(e, 1);
                else do_wall_jump(e, 1);
            }
        }
    }
}

static void climb_update(Env *e, const Room *r) {
    e->climb_no_move_timer -= DT;
    if (e->on_ground) e->stamina = CLIMB_MAX_STAMINA;
    /* jump off */
    if (e->jump_buffer > 0.f && (!e->ducking || can_unduck(e, r))) {
        if (e->move_x == -e->facing) do_wall_jump(e, -e->facing);
        else do_climb_jump(e);
        e->state = ST_NORMAL;
        return;
    }
    if (can_dash(e)) {
        dash_begin(e, r);
        return;
    }
    if (!e->grab_held) {
        e->state = ST_NORMAL;
        return;
    }
    /* no wall */
    if (!solid_at(e, r, e->x + e->facing, e->y)) {
        if (e->vy < 0.f) climb_hop(e, r);
        e->state = ST_NORMAL;
        return;
    }
    float target = 0.f;
    int try_slip = 0;
    if (e->climb_no_move_timer <= 0.f) {
        if (e->in_my == -1) {
            target = CLIMB_UP_SPEED;
            if (collide_at(e, r, e->x, e->y - 1) || (climb_hop_blocked_check(e, r) && slip_check(e, r, -1))) {
                if (e->vy < 0.f) e->vy = 0.f;
                target = 0.f;
                try_slip = 1;
            } else if (slip_check(e, r, 0)) {
                climb_hop(e, r);
                e->state = ST_NORMAL;
                return;
            }
        } else if (e->in_my == 1) {
            target = CLIMB_DOWN_SPEED;
            if (e->on_ground) {
                if (e->vy > 0.f) e->vy = 0.f;
                target = 0.f;
            }
        } else {
            try_slip = 1;
        }
    } else {
        try_slip = 1;
    }
    e->last_climb_move = signf_(target);
    if (try_slip && slip_check(e, r, 0)) target = CLIMB_SLIP_SPEED;
    e->vy = approach(e->vy, target, CLIMB_ACCEL * DT);
    if (e->in_my != 1 && e->vy > 0.f && !solid_at(e, r, e->x + e->facing, e->y + 1)) e->vy = 0.f;
    if (e->climb_no_move_timer <= 0.f) {
        if (e->last_climb_move == -1) e->stamina -= CLIMB_UP_COST * DT;
        else if (e->last_climb_move == 0) e->stamina -= CLIMB_STILL_COST * DT;
    }
    if (e->stamina <= 0.f) {
        e->state = ST_NORMAL;
        return;
    }
}

static void dash_update(Env *e, const Room *r) {
    if (fabsf(e->dash_dir_y) < 0.1f) {
        if (can_unduck(e, r) && e->jump_buffer > 0.f && e->jump_grace > 0.f) {
            do_super_jump(e);
            e->state = ST_NORMAL;
            e->dash_phase = 0;
            return;
        }
    }
    if (e->dash_dir_x == 0.f && e->dash_dir_y == -1.f) {
        if (e->jump_buffer > 0.f && can_unduck(e, r)) {
            if (solid_at(e, r, e->x + 5, e->y)) { do_super_wall_jump(e, -1); e->state = ST_NORMAL; e->dash_phase = 0; return; }
            if (solid_at(e, r, e->x - 5, e->y)) { do_super_wall_jump(e, 1); e->state = ST_NORMAL; e->dash_phase = 0; return; }
        }
    } else {
        if (e->jump_buffer > 0.f && can_unduck(e, r)) {
            for (int dir = 1; dir >= -1; dir -= 2) {
                if (wall_jump_check(e, r, dir)) {
                    if (e->facing == dir && e->grab_held && e->stamina > 0.f) do_climb_jump(e);
                    else do_wall_jump(e, -dir);
                    e->state = ST_NORMAL; e->dash_phase = 0; return;
                }
            }
        }
    }
}

/* ------------------------------------------------------------------------ */
/* Entities                                                                */
/* ------------------------------------------------------------------------ */
static inline int rect_overlap(int ax0, int ay0, int ax1, int ay1, int bx0, int by0, int bx1, int by1) {
    return ax0 < bx1 && bx0 < ax1 && ay0 < by1 && by0 < ay1;
}

static void entities_update(Env *e, const Room *r) {
    /* refill respawn */
    for (int i = 0; i < r->n_ent; i++) {
        if (e->refill_timer[i] > 0.f) {
            e->refill_timer[i] -= DT;
            if (e->refill_timer[i] < 0.f) e->refill_timer[i] = 0.f;
        }
    }
    /* crumble blocks: trigger when stood on / climbed on */
    int h = hb_h(e);
    for (int g = 0; g < r->n_groups; g++) {
        if (e->crumble_state[g] == 1) {
            e->crumble_timer[g] -= DT;
            if (e->crumble_timer[g] <= 0.f) {
                e->crumble_state[g] = 2;
                e->crumble_timer[g] = CRUMBLE_RESPAWN;
            }
        } else if (e->crumble_state[g] == 2) {
            e->crumble_timer[g] -= DT;
            if (e->crumble_timer[g] <= 0.f) e->crumble_timer[g] = 0.f;
        }
    }
    /* trigger detection: tiles directly under the feet, or beside when climbing */
    {
        int y_feet = e->y; /* row just below the hitbox */
        if (e->on_ground || e->state == ST_CLIMB) {
            int x0 = e->x - 4, x1 = e->x + 4 - 1;
            int cells[4][2];
            int nc = 0;
            if (e->on_ground) {
                cells[nc][0] = floordiv8(x0); cells[nc][1] = floordiv8(y_feet); nc++;
                cells[nc][0] = floordiv8(x1); cells[nc][1] = floordiv8(y_feet); nc++;
            }
            if (e->state == ST_CLIMB) {
                int sx = e->facing > 0 ? e->x + 4 : e->x - 5;
                cells[nc][0] = floordiv8(sx); cells[nc][1] = floordiv8(e->y - 1); nc++;
                cells[nc][0] = floordiv8(sx); cells[nc][1] = floordiv8(e->y - h); nc++;
            }
            for (int c = 0; c < nc; c++) {
                int tx = cells[c][0], ty = cells[c][1];
                if (tx < 0 || tx >= r->w || ty < 0 || ty >= r->h) continue;
                if (tile_at(r, tx, ty) != T_CRUMBLE) continue;
                int g = W.groups[r->tile_off + ty * r->w + tx];
                if (e->crumble_state[g] == 0) {
                    e->crumble_state[g] = 1;
                    e->crumble_timer[g] = CRUMBLE_DELAY;
                }
            }
        }
    }
    /* respawn gone crumble groups when the player does not overlap them */
    for (int g = 0; g < r->n_groups; g++) {
        if (e->crumble_state[g] == 2 && e->crumble_timer[g] <= 0.f) {
            e->crumble_state[g] = 0;
            if (collide_at(e, r, e->x, e->y)) { /* would trap the player: wait */
                e->crumble_state[g] = 2;
            }
        }
    }
}

/* player hitbox vs refills / springs / spikes. returns 1 if dead */
static int player_colliders(Env *e, const Room *r) {
    int px0, py0, px1, py1;
    hurtbox(e, &px0, &py0, &px1, &py1);
    for (int i = 0; i < r->n_ent; i++) {
        int k = r->ent_off + i;
        if (!rect_overlap(px0, py0, px1, py1, W.ent_x0[k], W.ent_y0[k], W.ent_x1[k], W.ent_y1[k])) continue;
        if (W.ent_type[k] == T_REFILL) {
            if (e->refill_timer[i] <= 0.f && (e->dashes < 1 || e->stamina < CLIMB_TIRED_THRESHOLD)) {
                e->dashes = 1;
                e->stamina = CLIMB_MAX_STAMINA;
                e->refill_timer[i] = REFILL_RESPAWN;
                e->freeze = 3; /* pickup freeze (not counted in-game time) */
            }
        } else if (W.ent_type[k] == T_SPRING) {
            if (e->vy >= 0.f) {
                /* super bounce */
                int top = W.ent_y0[k];
                int was_duck = e->ducking;
                e->ducking = 0;
                if (e->y != top) move_v(e, r, (float)(top - e->y), 0);
                (void)was_duck;
                e->dashes = 1;
                e->stamina = CLIMB_MAX_STAMINA;
                e->jump_grace = 0.f;
                e->var_jump_timer = SUPER_BOUNCE_VAR_JUMP_TIME;
                e->auto_jump = 1;
                e->auto_jump_timer = 0.f;
                e->dash_attack_timer = 0.f;
                e->wall_slide_timer = WALL_SLIDE_TIME;
                e->wall_boost_timer = 0.f;
                e->vx = 0.f;
                e->vy = SUPER_BOUNCE_SPEED;
                e->var_jump_speed = e->vy;
                e->state = ST_NORMAL;
                e->dash_phase = 0;
            }
        }
    }
    /* spikes (directional) */
    int tx0 = floordiv8(px0), tx1 = floordiv8(px1 - 1), ty0 = floordiv8(py0), ty1 = floordiv8(py1 - 1);
    for (int ty = ty0; ty <= ty1; ty++) {
        if (ty < 0 || ty >= r->h) continue;
        for (int tx = tx0; tx <= tx1; tx++) {
            if (tx < 0 || tx >= r->w) continue;
            uint8_t t = tile_at(r, tx, ty);
            int bx = tx * 8, by = ty * 8;
            switch (t) {
            case T_SPIKE_U:
                if (e->vy >= 0.f && e->y <= by + 8 && rect_overlap(px0, py0, px1, py1, bx, by + 5, bx + 8, by + 8)) return 1;
                break;
            case T_SPIKE_D:
                if (e->vy <= 0.f && rect_overlap(px0, py0, px1, py1, bx, by, bx + 8, by + 3)) return 1;
                break;
            case T_SPIKE_L: /* points left (attached to a wall on its right) */
                if (e->vx >= 0.f && rect_overlap(px0, py0, px1, py1, bx + 5, by, bx + 8, by + 8)) return 1;
                break;
            case T_SPIKE_R:
                if (e->vx <= 0.f && rect_overlap(px0, py0, px1, py1, bx, by, bx + 3, by + 8)) return 1;
                break;
            default:
                break;
            }
        }
    }
    return 0;
}

static int overlaps_spikes(const Env *e, const Room *r) {
    int px0, py0, px1, py1;
    hurtbox(e, &px0, &py0, &px1, &py1);
    int tx0 = floordiv8(px0), tx1 = floordiv8(px1 - 1), ty0 = floordiv8(py0), ty1 = floordiv8(py1 - 1);
    for (int ty = ty0; ty <= ty1; ty++) {
        if (ty < 0 || ty >= r->h) continue;
        for (int tx = tx0; tx <= tx1; tx++) {
            if (tx < 0 || tx >= r->w) continue;
            uint8_t t = tile_at(r, tx, ty);
            int bx = tx * 8, by = ty * 8;
            if ((t == T_SPIKE_U && rect_overlap(px0, py0, px1, py1, bx, by + 5, bx + 8, by + 8)) ||
                (t == T_SPIKE_D && rect_overlap(px0, py0, px1, py1, bx, by, bx + 8, by + 3)) ||
                (t == T_SPIKE_L && rect_overlap(px0, py0, px1, py1, bx + 5, by, bx + 8, by + 8)) ||
                (t == T_SPIKE_R && rect_overlap(px0, py0, px1, py1, bx, by, bx + 3, by + 8)))
                return 1;
        }
    }
    return 0;
}

/* 0: not touching, 1: side exit, 2: top exit (upward transition) */
static int touching_exit(const Env *e, const Room *r) {
    int h = hb_h(e);
    int px0 = e->x - 4, px1 = e->x + 4, py0 = e->y - h, py1 = e->y;
    int tx0 = floordiv8(px0), tx1 = floordiv8(px1 - 1), ty0 = floordiv8(py0), ty1 = floordiv8(py1 - 1);
    for (int ty = ty0; ty <= ty1; ty++) {
        if (ty < 0 || ty >= r->h) continue;
        for (int tx = tx0; tx <= tx1; tx++) {
            if (tx < 0 || tx >= r->w) continue;
            if (tile_at(r, tx, ty) == T_EXIT) return ty == 0 ? 2 : 1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------------ */
/* Reset / room entry                                                        */
/* ------------------------------------------------------------------------ */
static void reset_room_entities(Env *e) {
    memset(e->refill_timer, 0, sizeof(e->refill_timer));
    memset(e->crumble_timer, 0, sizeof(e->crumble_timer));
    memset(e->crumble_state, 0, sizeof(e->crumble_state));
}

static void reset_player_at_spawn(Env *e) {
    const Room *r = &W.rooms[e->room];
    e->x = e->spawn_x;
    e->y = e->spawn_y;
    e->rx = e->ry = 0.f;
    e->vx = e->vy = 0.f;
    e->state = ST_NORMAL;
    e->facing = 1;
    e->dashes = 1;
    e->stamina = CLIMB_MAX_STAMINA;
    e->max_fall = MAX_FALL;
    e->jump_grace = 0.f;
    e->var_jump_timer = e->var_jump_speed = 0.f;
    e->auto_jump = 0;
    e->auto_jump_timer = 0.f;
    e->force_move_x = 0;
    e->force_move_x_timer = 0.f;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->wall_slide_dir = 0;
    e->wall_boost_timer = 0.f;
    e->wall_boost_dir = 0;
    e->wall_speed_retention_timer = 0.f;
    e->wall_speed_retained = 0.f;
    e->hop_wait_x = 0;
    e->hop_wait_x_speed = 0.f;
    e->climb_no_move_timer = 0.f;
    e->last_climb_move = 0;
    e->dash_cooldown = e->dash_refill_cooldown = e->dash_attack_timer = 0.f;
    e->dash_phase = 0;
    e->dash_timer = 0.f;
    e->dash_dir_x = e->dash_dir_y = 0.f;
    e->before_dash_vx = e->before_dash_vy = 0.f;
    e->dash_started_on_ground = 0;
    e->ducking = 0;
    e->on_ground = 0;
    e->jump_buffer = e->dash_buffer = 0.f;
    e->move_x = 0;
    e->freeze = 0;
    e->aim_x = 1.f;
    e->aim_y = 0.f;
    e->room_frames = 0;
    reset_room_entities(e);
    (void)r;
}

void sim_reset(Env *envs, int n, const int *rooms) {
    for (int i = 0; i < n; i++) {
        Env *e = &envs[i];
        memset(e, 0, sizeof(Env));
        int ri = rooms ? rooms[i] : 0;
        if (ri < 0) ri = 0;
        if (ri >= W.n_rooms) ri = W.n_rooms - 1;
        e->room = ri;
        e->spawn_x = W.rooms[ri].spawn_x;
        e->spawn_y = W.rooms[ri].spawn_y;
        reset_player_at_spawn(e);
        e->last_dist = total_dist(e);
    }
}

/* room transition: keep momentum (rules per exit direction), refill dash & stamina */
static void enter_next_room(Env *e, int exit_dir) {
    e->room += 1;
    const Room *r = &W.rooms[e->room];
    e->spawn_x = r->spawn_x;
    e->spawn_y = r->spawn_y;
    e->x = r->spawn_x;
    e->y = r->spawn_y;
    e->rx = e->ry = 0.f;
    e->room_frames = 0;
    reset_room_entities(e);
    /* if carried momentum leaves us inside a wall, fall back to a clean spawn */
    if (collide_at(e, r, e->x, e->y)) {
        e->ducking = 0;
        if (collide_at(e, r, e->x, e->y)) reset_player_at_spawn(e);
    }
    e->wall_speed_retention_timer = 0.f;
    e->hop_wait_x = 0;
    /* OnTransition */
    e->dashes = 1;
    e->stamina = CLIMB_MAX_STAMINA;
    e->wall_slide_timer = WALL_SLIDE_TIME;
    e->jump_grace = 0.f;
    e->force_move_x_timer = 0.f;
    e->force_move_x = 0;
    if (exit_dir == 2) { /* upward transition: forced jump */
        e->vx = 0.f;
        e->vy = JUMP_SPEED;
        e->var_jump_speed = JUMP_SPEED;
        e->var_jump_timer = VAR_JUMP_TIME;
        e->auto_jump = 1;
        e->auto_jump_timer = 0.f;
        e->dash_cooldown = DASH_COOLDOWN;
    }
    e->exit_dir = exit_dir;
}

/* ------------------------------------------------------------------------ */
/* One frame                                                                 */
/* ------------------------------------------------------------------------ */
static void frame(Env *e, int mx, int my, int jump, int dash, int grab) {
    const Room *r = &W.rooms[e->room];
    e->event = 0;
    /* input (buffers tick even during freeze) */
    e->in_mx = mx;
    e->in_my = my;
    e->jump_held = jump;
    e->grab_held = grab;
    if (e->jump_buffer > 0.f) e->jump_buffer -= DT;
    if (e->dash_buffer > 0.f) e->dash_buffer -= DT;
    if (jump && !e->prev_jump) e->jump_buffer = INPUT_BUFFER;
    if (dash && !e->prev_dash) e->dash_buffer = INPUT_BUFFER;
    if (!jump) e->jump_buffer = 0.f;   /* buffer only survives while the button is held */
    if (!dash) e->dash_buffer = 0.f;
    e->prev_jump = jump;
    e->prev_dash = dash;

    if (e->freeze > 0) {
        e->freeze--;
        if (W.freeze_counts) { e->room_frames++; e->ep_frames++; e->chapter_frames++; }
        return;
    }
    e->room_frames++;
    e->ep_frames++;
    e->chapter_frames++;

    /* --- vars --- */
    if (e->vy >= 0.f) e->on_ground = collide_rect(e, r, e->x - 4, e->y - hb_h(e) + 1, 8, hb_h(e), 0);
    else e->on_ground = 0;

    if (e->wall_slide_dir != 0) {
        e->wall_slide_timer = fmaxf(e->wall_slide_timer - DT, 0.f);
        e->wall_slide_dir = 0;
    }
    if (e->wall_boost_timer > 0.f) {
        e->wall_boost_timer -= DT;
        if (mx == e->wall_boost_dir && mx != 0) {
            e->vx = WALL_JUMP_H_SPEED * (float)mx;
            e->stamina += CLIMB_JUMP_COST;
            e->wall_boost_timer = 0.f;
        }
    }
    if (e->on_ground && e->state != ST_CLIMB) {
        e->auto_jump = 0;
        e->stamina = CLIMB_MAX_STAMINA;
        e->wall_slide_timer = WALL_SLIDE_TIME;
    }
    if (e->dash_attack_timer > 0.f) e->dash_attack_timer -= DT;
    if (e->on_ground) e->jump_grace = JUMP_GRACE_TIME;
    else if (e->jump_grace > 0.f) e->jump_grace -= DT;
    if (e->dash_cooldown > 0.f) e->dash_cooldown -= DT;
    if (e->dash_refill_cooldown > 0.f) e->dash_refill_cooldown -= DT;
    else if (e->on_ground && !overlaps_spikes(e, r)) e->dashes = 1;
    if (e->var_jump_timer > 0.f) e->var_jump_timer -= DT;
    if (e->auto_jump_timer > 0.f) {
        if (e->auto_jump) {
            e->auto_jump_timer -= DT;
            if (e->auto_jump_timer <= 0.f) e->auto_jump = 0;
        } else e->auto_jump_timer = 0.f;
    }
    if (e->force_move_x_timer > 0.f) {
        e->force_move_x_timer -= DT;
        e->move_x = e->force_move_x;
    } else {
        e->move_x = mx;
    }
    if (e->move_x != 0 && e->state != ST_CLIMB) e->facing = e->move_x;
    /* aim (raw input, 8 directions, normalised) */
    if (mx == 0 && my == 0) { e->aim_x = (float)e->facing; e->aim_y = 0.f; }
    else if (mx != 0 && my != 0) { e->aim_x = 0.70710677f * (float)mx; e->aim_y = 0.70710677f * (float)my; }
    else { e->aim_x = (float)mx; e->aim_y = (float)my; }
    /* wall speed retention */
    if (e->wall_speed_retention_timer > 0.f) {
        if (signf_(e->vx) == -signf_(e->wall_speed_retained)) e->wall_speed_retention_timer = 0.f;
        else if (!collide_at(e, r, e->x + signf_(e->wall_speed_retained), e->y)) {
            e->vx = e->wall_speed_retained;
            e->wall_speed_retention_timer = 0.f;
        } else e->wall_speed_retention_timer -= DT;
    }
    /* hop wait */
    if (e->hop_wait_x != 0) {
        if (signf_(e->vx) == -e->hop_wait_x || e->vy > 0.f) e->hop_wait_x = 0;
        else if (!collide_at(e, r, e->x + e->hop_wait_x, e->y)) {
            e->vx = e->hop_wait_x_speed;
            e->hop_wait_x = 0;
        }
    }

    /* --- state machine --- */
    switch (e->state) {
    case ST_NORMAL: normal_update(e, r); break;
    case ST_CLIMB: climb_update(e, r); break;
    case ST_DASH:
        dash_update(e, r);
        if (e->state == ST_DASH) dash_coroutine(e, r);
        break;
    }
    if (e->freeze > 0 && e->state == ST_DASH && e->dash_phase == 1) {
        /* dash just began: no movement this frame (speed zeroed) */
    }

    /* --- post-state: dash floor snap, falling un-duck --- */
    if (!e->on_ground && e->dash_attack_timer > 0.f && e->dash_dir_y == 0.f && e->vy >= 0.f) {
        for (int i = 1; i <= DASH_V_FLOOR_SNAP_DIST; i++) {
            if (collide_at(e, r, e->x, e->y + i)) { move_v_exact(e, r, i - 1, 0); break; }
        }
    }
    if (e->ducking && !e->on_ground && e->vy > 0.f && e->jump_grace <= 0.f && can_unduck_at(e, r, e->x, e->y))
        e->ducking = 0;

    /* --- movement --- */
    e->dash_attack_timer_prev = e->dash_attack_timer;
    move_h(e, r, e->vx * DT, 1);
    move_v(e, r, e->vy * DT, 1);

    /* --- entities, hazards, exits --- */
    entities_update(e, r);
    int dead = player_colliders(e, r);
    if (!dead && (e->y - hb_h(e)) >= r->h * 8) dead = 1; /* fell out of the room */
    if (dead) {
        e->dead = 1;
        e->event |= 1;
        return;
    }
    int ex = touching_exit(e, r);
    if (ex) {
        e->rooms_cleared++;
        e->event |= 2;
        if (e->room + 1 >= W.n_rooms) {
            e->done = 1;
            e->event |= 4;
        } else {
            e->chapter_frames += W.transition_frames;
            enter_next_room(e, ex);
        }
    }
}

/* ------------------------------------------------------------------------ */
/* Public API                                                                */
/* ------------------------------------------------------------------------ */
int sim_state_size(void) { return (int)sizeof(Env); }
int sim_obs_dim(void) { return OBS_DIM; }
int sim_max_rooms(void) { return MAX_ROOMS; }
int sim_max_ent(void) { return MAX_ENT; }
int sim_max_groups(void) { return MAX_GROUPS; }

void sim_set_world(int n_rooms, const int *room_info, /* per room: w,h,spawn_x,spawn_y,tile_off,dist_off,ent_off,n_ent,n_groups */
                   const float *room_len, const float *room_suffix,
                   uint8_t *tiles, int8_t *groups, float *dist,
                   int *ent_type, int *ex0, int *ey0, int *ex1, int *ey1,
                   int transition_frames, int death_frames, int freeze_counts) {
    W.n_rooms = n_rooms;
    for (int i = 0; i < n_rooms; i++) {
        const int *ri = room_info + 9 * i;
        Room *r = &W.rooms[i];
        r->w = ri[0]; r->h = ri[1]; r->spawn_x = ri[2]; r->spawn_y = ri[3];
        r->tile_off = ri[4]; r->dist_off = ri[5]; r->ent_off = ri[6]; r->n_ent = ri[7]; r->n_groups = ri[8];
        r->length = room_len[i];
        r->suffix = room_suffix[i];
    }
    W.tiles = tiles; W.groups = groups; W.dist = dist;
    W.ent_type = ent_type; W.ent_x0 = ex0; W.ent_y0 = ey0; W.ent_x1 = ex1; W.ent_y1 = ey1;
    W.transition_frames = transition_frames;
    W.death_frames = death_frames;
    W.freeze_counts = freeze_counts;
}

/* Decode a discrete action id in [0,72): mx(3) x my(3) x jump(2) x dash(2) x grab(2) */
static inline void decode(int a, int *mx, int *my, int *j, int *d, int *g) {
    *mx = a % 3 - 1;
    *my = (a / 3) % 3 - 1;
    *j = (a / 9) % 2;
    *d = (a / 18) % 2;
    *g = (a / 36) % 2;
}

static void step_one(Env *e, int a, int frameskip, const RewardCfg *cfg, float *rew, uint8_t *done, uint8_t *trunc) {
    int mx, my, j, d, g;
    decode(a, &mx, &my, &j, &d, &g);
    float R = 0.f;
    *done = 0;
    *trunc = 0;
    if (e->done || e->dead) { *rew = 0.f; *done = 1; return; }
    for (int k = 0; k < frameskip; k++) {
        int prev_room = e->room;
        frame(e, mx, my, j, d, g);
        R -= cfg->time_penalty;
        if (e->dead) {
            R -= cfg->death_penalty;
            if (cfg->respawn_on_death) {
                e->deaths++;
                e->chapter_frames += W.death_frames;
                e->dead = 0;
                reset_player_at_spawn(e);
                e->last_dist = total_dist(e);
                continue;
            }
            *done = 1;
            break;
        }
        float nd = total_dist(e);
        if (e->event & 2) R += cfg->room_bonus;
        if (e->done) {
            R += cfg->prog_scale * e->last_dist; /* remaining distance collapses to 0 */
            R += cfg->finish_bonus;
            e->last_dist = 0.f;
            *done = 1;
            break;
        }
        (void)prev_room;
        R += cfg->prog_scale * (e->last_dist - nd);
        e->last_dist = nd;
    }
    if (!*done && cfg->max_ep_frames > 0 && e->ep_frames >= cfg->max_ep_frames) *trunc = 1;
    *rew = R;
}

void sim_step(Env *envs, int n, const int *actions, int frameskip, const RewardCfg *cfg,
              float *rew, uint8_t *done, uint8_t *trunc, int nthreads) {
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(nthreads);
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
    for (int i = 0; i < n; i++) step_one(&envs[i], actions[i], frameskip, cfg, &rew[i], &done[i], &trunc[i]);
}

/* raw single frame with explicit inputs (for tests / scripted runs) */
void sim_frame(Env *e, int mx, int my, int jump, int dash, int grab) { frame(e, mx, my, jump, dash, grab); }

static void obs_one(const Env *e, float *o) {
    const Room *r = &W.rooms[e->room];
    memset(o, 0, sizeof(float) * OBS_DIM);
    float pw = (float)(r->w * 8), ph = (float)(r->h * 8);
    int k = 0;
    o[k++] = e->x / pw;
    o[k++] = e->y / ph;
    o[k++] = (float)(((e->x % 8) + 8) % 8) / 8.f;
    o[k++] = (float)(((e->y % 8) + 8) % 8) / 8.f;
    o[k++] = e->rx;
    o[k++] = e->ry;
    o[k++] = e->vx / 240.f;
    o[k++] = e->vy / 240.f;
    o[k++] = (float)e->dashes;
    o[k++] = e->stamina / CLIMB_MAX_STAMINA;
    o[k++] = e->state == ST_NORMAL;
    o[k++] = e->state == ST_CLIMB;
    o[k++] = e->state == ST_DASH;
    o[k++] = (float)e->facing;
    o[k++] = (float)e->on_ground;
    o[k++] = (float)e->ducking;
    o[k++] = (float)wall_jump_check(e, r, 1);
    o[k++] = (float)wall_jump_check(e, r, -1);
    o[k++] = e->var_jump_timer / VAR_JUMP_TIME;
    o[k++] = e->var_jump_speed / 240.f;
    o[k++] = e->jump_grace / JUMP_GRACE_TIME;
    o[k++] = (float)e->auto_jump;
    o[k++] = e->force_move_x_timer / 0.2f * (float)e->force_move_x;
    o[k++] = e->wall_slide_timer / WALL_SLIDE_TIME;
    o[k++] = e->dash_cooldown / DASH_COOLDOWN;
    o[k++] = e->dash_refill_cooldown / DASH_REFILL_COOLDOWN;
    o[k++] = e->dash_attack_timer / DASH_ATTACK_TIME;
    o[k++] = e->dash_phase * 0.5f;
    o[k++] = e->dash_timer / DASH_TIME;
    o[k++] = e->dash_dir_x;
    o[k++] = e->dash_dir_y;
    o[k++] = e->jump_buffer / INPUT_BUFFER;
    o[k++] = e->dash_buffer / INPUT_BUFFER;
    o[k++] = (float)e->prev_jump;
    o[k++] = (float)e->prev_dash;
    o[k++] = e->freeze / 3.f;
    o[k++] = e->wall_speed_retention_timer / WALL_SPEED_RETENTION_TIME;
    o[k++] = e->wall_speed_retained / 240.f;
    o[k++] = e->max_fall / 240.f;
    o[k++] = (float)e->hop_wait_x;
    o[k++] = e->climb_no_move_timer / CLIMB_NO_MOVE_TIME;
    o[k++] = e->wall_boost_timer / CLIMB_JUMP_BOOST_TIME;
    float d0 = room_dist(r, e->x, e->y);
    o[k++] = fminf(d0, 2000.f) / 320.f;
    float gx = room_dist(r, e->x + 2, e->y) - room_dist(r, e->x - 2, e->y);
    float gy = room_dist(r, e->x, e->y + 2) - room_dist(r, e->x, e->y - 2);
    o[k++] = fmaxf(-1.f, fminf(1.f, gx / 4.f));
    o[k++] = fmaxf(-1.f, fminf(1.f, gy / 4.f));
    o[k++] = fminf((float)e->room_frames / 600.f, 2.f);
    o[k++] = (float)e->wall_slide_dir;
    o[k++] = (float)e->grab_held;
    /* k == N_SCALARS */
    o[N_SCALARS + e->room] = 1.f;
    float *g = o + N_SCALARS + MAX_ROOMS;
    int ctx = floordiv8(e->x), cty = floordiv8(e->y - 6);
    for (int vy = 0; vy < VIEW_H; vy++) {
        for (int vx = 0; vx < VIEW_W; vx++) {
            int tx = ctx + vx - VIEW_W / 2, ty = cty + vy - VIEW_H / 2;
            float *c = g + (vy * VIEW_W + vx) * NCH;
            if (tx < 0 || tx >= r->w || ty < 0) { c[0] = 1.f; continue; }
            if (ty >= r->h) { c[1] = 1.f; continue; }
            uint8_t t = tile_at(r, tx, ty);
            switch (t) {
            case T_SOLID: c[0] = 1.f; break;
            case T_SPIKE_U: case T_SPIKE_D: case T_SPIKE_L: case T_SPIKE_R: c[1] = 1.f; break;
            case T_SPRING: c[3] = 1.f; break;
            case T_EXIT: c[5] = 1.f; break;
            case T_CRUMBLE: {
                int gi = W.groups[r->tile_off + ty * r->w + tx];
                int st = e->crumble_state[gi];
                c[0] = st != 2 ? 1.f : 0.f;
                c[4] = st == 0 ? 1.f : (st == 1 ? 0.5f : 0.f) + 0.25f * (st == 1 ? 0.f : 0.f);
                if (st == 2) c[4] = 0.1f;
                break;
            }
            case T_REFILL: {
                /* find the entity at this tile */
                for (int i = 0; i < r->n_ent; i++) {
                    int kk = r->ent_off + i;
                    if (W.ent_type[kk] != T_REFILL) continue;
                    if ((W.ent_x0[kk] + 4) / 8 == tx && (W.ent_y0[kk] + 4) / 8 == ty) {
                        c[2] = e->refill_timer[i] <= 0.f ? 1.f : -0.5f;
                        break;
                    }
                }
                break;
            }
            default: break;
            }
        }
    }
}

void sim_obs(const Env *envs, int n, float *obs, int nthreads) {
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(nthreads);
#pragma omp parallel for schedule(static) if (n >= 256)
#endif
    for (int i = 0; i < n; i++) obs_one(&envs[i], obs + (size_t)i * OBS_DIM);
}

/* compact info for logging / cells / rendering: 16 floats per env */
#define INFO_DIM 16
int sim_info_dim(void) { return INFO_DIM; }
void sim_info(const Env *envs, int n, float *out) {
    for (int i = 0; i < n; i++) {
        const Env *e = &envs[i];
        float *o = out + (size_t)i * INFO_DIM;
        o[0] = (float)e->room;
        o[1] = (float)e->x;
        o[2] = (float)e->y;
        o[3] = e->vx;
        o[4] = e->vy;
        o[5] = (float)e->dashes;
        o[6] = (float)e->state;
        o[7] = e->stamina;
        o[8] = (float)e->chapter_frames;
        o[9] = (float)e->room_frames;
        o[10] = (float)e->ep_frames;
        o[11] = (float)e->deaths;
        o[12] = (float)e->rooms_cleared;
        o[13] = (float)(e->done ? 1 : 0) + (e->dead ? 2.f : 0.f);
        o[14] = e->last_dist;
        o[15] = (float)(e->facing * (1 + e->ducking));
    }
}

/* entity dynamic state for rendering: refill timers (MAX_ENT) then crumble states (MAX_GROUPS) */
void sim_entities(const Env *e, float *out) {
    for (int i = 0; i < MAX_ENT; i++) out[i] = e->refill_timer[i];
    for (int g = 0; g < MAX_GROUPS; g++) out[MAX_ENT + g] = (float)e->crumble_state[g];
}

/* set the episode frame counter (for curriculum starts) */
void sim_set_ep_frames(Env *envs, int n, int v) {
    for (int i = 0; i < n; i++) envs[i].ep_frames = v;
}

/* ------------------------------------------------------------------------ */
/* Distance field: Dial's algorithm over player positions (bottom-center).   */
/* A position is free if a reduced hitbox (6 x 8, bottom aligned) overlaps    */
/* no solid / spike. Exit positions are sources. Blocked cells cost x500.    */
/* ------------------------------------------------------------------------ */
static int free_pos(const uint8_t *tiles, int w, int h, int px, int py, int *is_exit) {
    int x0 = px - 3, x1 = px + 3, y0 = py - 8, y1 = py; /* [x0,x1)x[y0,y1) */
    *is_exit = 0;
    int free_ = 1;
    for (int yy = floordiv8(y0); yy <= floordiv8(y1 - 1); yy++) {
        for (int xx = floordiv8(x0); xx <= floordiv8(x1 - 1); xx++) {
            if (xx < 0 || xx >= w || yy < 0) { free_ = 0; continue; }
            if (yy >= h) continue;
            uint8_t t = tiles[yy * w + xx];
            int bx = xx * 8, by = yy * 8;
            switch (t) {
            case T_SOLID: case T_CRUMBLE: free_ = 0; break;
            case T_SPIKE_U: if (rect_overlap(x0, y0, x1, y1, bx, by + 4, bx + 8, by + 8)) free_ = 0; break;
            case T_SPIKE_D: if (rect_overlap(x0, y0, x1, y1, bx, by, bx + 8, by + 4)) free_ = 0; break;
            case T_SPIKE_L: if (rect_overlap(x0, y0, x1, y1, bx + 4, by, bx + 8, by + 8)) free_ = 0; break;
            case T_SPIKE_R: if (rect_overlap(x0, y0, x1, y1, bx, by, bx + 4, by + 8)) free_ = 0; break;
            case T_EXIT: *is_exit = 1; break;
            default: break;
            }
        }
    }
    return free_;
}

void sim_distance_field(const uint8_t *tiles, int w, int h, float *out) {
    int pw = w * 8, ph = h * 8 + 1;
    int n = pw * ph;
    int *dist = (int *)malloc(sizeof(int) * n);
    uint8_t *fr = (uint8_t *)malloc(n);
    const int INF = 0x3fffffff;
    /* bucket queue with circular buckets (max edge cost 14*500) */
    const int MAXC = 14 * 500 + 1;
    int *bucket_head = (int *)malloc(sizeof(int) * MAXC);
    int *next = (int *)malloc(sizeof(int) * n * 9);
    int *node = (int *)malloc(sizeof(int) * n * 9);
    int pool = 0, cap = n * 9;
    for (int i = 0; i < MAXC; i++) bucket_head[i] = -1;
    int queued = 0;
    for (int py = 0; py < ph; py++) {
        for (int px = 0; px < pw; px++) {
            int ex;
            int f = free_pos(tiles, w, h, px, py, &ex);
            int id = py * pw + px;
            fr[id] = (uint8_t)f;
            dist[id] = INF;
            if (ex && f) {
                dist[id] = 0;
                if (pool < cap) { node[pool] = id; next[pool] = bucket_head[0]; bucket_head[0] = pool; pool++; queued++; }
            }
        }
    }
    int cur = 0, curd = 0;
    int empty_rounds = 0;
    while (queued > 0 && empty_rounds < MAXC + 1) {
        int b = cur % MAXC;
        if (bucket_head[b] < 0) { cur++; curd++; empty_rounds++; continue; }
        empty_rounds = 0;
        int p = bucket_head[b];
        bucket_head[b] = next[p];
        queued--;
        int id = node[p];
        if (dist[id] != curd) continue;
        int px = id % pw, py = id / pw;
        for (int dy = -1; dy <= 1; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (!dx && !dy) continue;
                int nx = px + dx, ny = py + dy;
                if (nx < 0 || nx >= pw || ny < 0 || ny >= ph) continue;
                int nid = ny * pw + nx;
                int c = (dx && dy) ? 14 : 10;
                if (!fr[nid]) c *= 500;
                int nd = curd + c;
                if (nd < dist[nid]) {
                    dist[nid] = nd;
                    if (pool >= cap) { /* compact: should not happen often */
                        continue;
                    }
                    int nb = nd % MAXC;
                    node[pool] = nid; next[pool] = bucket_head[nb]; bucket_head[nb] = pool; pool++; queued++;
                }
            }
        }
    }
    for (int i = 0; i < n; i++) out[i] = dist[i] >= INF ? 1e6f : dist[i] / 10.f;
    free(dist); free(fr); free(bucket_head); free(next); free(node);
}
