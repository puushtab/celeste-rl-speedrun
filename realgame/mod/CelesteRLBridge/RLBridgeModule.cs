// CelesteRLBridge: lets an external process (the Python env in celeste_rl/realgame)
// drive the real game frame by frame over a local TCP socket.
//
// Written in C# 5 on purpose: it builds with the csc.exe that ships with Windows
// (see build.ps1), so no .NET SDK is needed.
//
// Protocol: one text line per request, one JSON line per reply. See README.md.
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Text;
using System.Threading;
using Microsoft.Xna.Framework;
using Microsoft.Xna.Framework.Input;
using Monocle;

namespace Celeste.Mod.RLBridge {
    public class RLBridgeModule : EverestModule {
        public static RLBridgeModule Instance;

        const int DefaultPort = 32290;
        const string Tag = "RLBridge";

        // button bits, shared with the Python side
        const int BL = 1, BR = 2, BU = 4, BD = 8, BJ = 16, BX = 32, BG = 64;
        // second keys of a button (0.3+): pressing one the frame after the other is a new press, which
        // one key cannot do, and the crouch dash is a button of its own. TAS files use all of them.
        const int BJ2 = 128, BX2 = 256, BZ = 512, BZ2 = 1024;

        TcpListener listener;
        Thread netThread;
        volatile bool running;
        volatile TcpClient client;
        volatile int connId;      // commands carry the id of the connection that sent them
        StreamWriter writer;
        readonly BlockingCollection<string> commands = new BlockingCollection<string>();

        // game-thread state
        bool controlled;          // a client is attached and owns the inputs
        int mask;                 // buttons held for the frame being simulated
        long frames;              // frames simulated under control
        int budgetMs = 30;        // max time spent serving requests per outer Update
        int drawEvery = 1;        // draw 1 of every N Draw calls while controlled
        int drawCount;
        bool sawDeath;
        bool paced;               // play one frame per window update (true 60 fps), for watching
        int pendingFrames;        // paced step in progress
        bool pendingReset;        // paced reset in progress
        int resetGuard, resetStable;
        FileStream recStream;     // raw gameplay frames while recording
        Color[] recPixels;
        byte[] recBytes;
        int recFrames;
        Action updateVirtualInputs;
        FieldInfo onGroundField;
        GameTime lastGameTime;
        On.Monocle.Engine.orig_Update origUpdate;
        Engine engine;

        public RLBridgeModule() {
            Instance = this;
        }

        public override void Load() {
            MethodInfo m = typeof(MInput).GetMethod("UpdateVirtualInputs", BindingFlags.NonPublic | BindingFlags.Static);
            updateVirtualInputs = (Action) Delegate.CreateDelegate(typeof(Action), m);
            onGroundField = typeof(Player).GetField("onGround", BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.Instance);

            On.Monocle.Engine.Update += OnEngineUpdate;
            On.Monocle.Engine.Draw += OnEngineDraw;
            On.Monocle.MInput.Update += OnInputUpdate;

            int port = DefaultPort;
            string env = Environment.GetEnvironmentVariable("CELESTE_RL_PORT");
            if (!string.IsNullOrEmpty(env)) {
                int.TryParse(env, out port);
            }
            running = true;
            listener = new TcpListener(IPAddress.Loopback, port);
            listener.Start();
            netThread = new Thread(NetLoop);
            netThread.IsBackground = true;
            netThread.Name = "RLBridge";
            netThread.Start();
            Logger.Log(LogLevel.Info, Tag, "Listening on 127.0.0.1:" + port);
        }

        public override void Unload() {
            running = false;
            On.Monocle.Engine.Update -= OnEngineUpdate;
            On.Monocle.Engine.Draw -= OnEngineDraw;
            On.Monocle.MInput.Update -= OnInputUpdate;
            try { listener.Stop(); } catch (Exception) { }
            DropClient();
        }

        // ------------------------------------------------------------------ network thread

        void NetLoop() {
            while (running) {
                TcpClient c;
                try {
                    c = listener.AcceptTcpClient();
                } catch (Exception) {
                    return;
                }
                try {
                    c.NoDelay = true;
                    NetworkStream s = c.GetStream();
                    writer = new StreamWriter(s, new UTF8Encoding(false));
                    writer.NewLine = "\n";
                    int id = connId + 1;
                    connId = id;
                    client = c;
                    Logger.Log(LogLevel.Info, Tag, "Client connected");
                    StreamReader reader = new StreamReader(s, new UTF8Encoding(false));
                    string line;
                    while ((line = reader.ReadLine()) != null) {
                        commands.Add(id + " " + line);
                    }
                } catch (Exception) {
                }
                commands.Add(connId + " close");
                Logger.Log(LogLevel.Info, Tag, "Client disconnected");
                // wait until the game thread has dropped this client before accepting another
                while (running && client != null) {
                    Thread.Sleep(10);
                }
            }
        }

        void DropClient() {
            TcpClient c = client;
            client = null;
            controlled = false;
            mask = 0;
            pendingFrames = 0;
            pendingReset = false;
            StopRecording();
            if (c != null) {
                try { c.Close(); } catch (Exception) { }
            }
        }

        void Reply(string json) {
            try {
                writer.WriteLine(json);
                writer.Flush();
            } catch (Exception) {
            }
        }

        // ------------------------------------------------------------------ hooks

        void OnEngineDraw(On.Monocle.Engine.orig_Draw orig, Engine self, GameTime gameTime) {
            if (controlled && drawEvery != 1) {
                drawCount++;
                if (drawEvery <= 0 || drawCount % drawEvery != 0) {
                    return;
                }
            }
            orig(self, gameTime);
            if (recStream != null && Engine.Scene is Level) {
                Capture();
            }
        }

        // Appends the 320x180 gameplay buffer (before the HUD and the upscale) to the recording.
        void Capture() {
            try {
                Microsoft.Xna.Framework.Graphics.RenderTarget2D t = GameplayBuffers.Level.Target;
                int n = t.Width * t.Height;
                if (recPixels == null || recPixels.Length != n) {
                    recPixels = new Color[n];
                    recBytes = new byte[n * 3];
                }
                if (recFrames == 0) {
                    byte[] head = new byte[8];
                    BitConverter.GetBytes(t.Width).CopyTo(head, 0);
                    BitConverter.GetBytes(t.Height).CopyTo(head, 4);
                    recStream.Write(head, 0, 8);
                }
                t.GetData<Color>(recPixels);
                for (int i = 0, j = 0; i < n; i++) {
                    Color c = recPixels[i];
                    recBytes[j++] = c.R;
                    recBytes[j++] = c.G;
                    recBytes[j++] = c.B;
                }
                recStream.Write(recBytes, 0, recBytes.Length);
                recFrames++;
            } catch (Exception e) {
                Logger.Log(LogLevel.Warn, Tag, "Capture failed: " + e);
                StopRecording();
            }
        }

        void StopRecording() {
            if (recStream != null) {
                try { recStream.Close(); } catch (Exception) { }
                recStream = null;
            }
        }

        void OnInputUpdate(On.Monocle.MInput.orig_Update orig) {
            if (!controlled) {
                orig();
                return;
            }
            // Replace the real devices by our held-button set. Buffers and press edges are
            // then computed by the game's own virtual inputs, exactly as for a human.
            Settings st = Settings.Instance;
            List<Keys> keys = new List<Keys>(7);
            if ((mask & BL) != 0) AddKey(keys, st.Left);
            if ((mask & BR) != 0) AddKey(keys, st.Right);
            if ((mask & BU) != 0) AddKey(keys, st.Up);
            if ((mask & BD) != 0) AddKey(keys, st.Down);
            if ((mask & BJ) != 0) AddKey(keys, st.Jump);
            if ((mask & BX) != 0) AddKey(keys, st.Dash);
            if ((mask & BG) != 0) AddKey(keys, st.Grab);
            if ((mask & BJ2) != 0) AddKey(keys, st.Jump, 1);
            if ((mask & BX2) != 0) AddKey(keys, st.Dash, 1);
            if ((mask & BZ) != 0) AddKey(keys, st.DemoDash, 0);
            if ((mask & BZ2) != 0) AddKey(keys, st.DemoDash, 1);
            MInput.KeyboardData kb = MInput.Keyboard;
            kb.PreviousState = kb.CurrentState;
            kb.CurrentState = new KeyboardState(keys.ToArray());
            MInput.GamePadData[] pads = MInput.GamePads;
            for (int i = 0; i < pads.Length; i++) {
                pads[i].PreviousState = pads[i].CurrentState;
                pads[i].CurrentState = new GamePadState();
            }
            updateVirtualInputs();
        }

        static void AddKey(List<Keys> keys, Binding b, int which = 0) {
            if (b != null && b.Keyboard != null && b.Keyboard.Count > which) {
                keys.Add(b.Keyboard[which]);
            }
        }

        // Gives jump, dash and crouch dash two keyboard keys each (keys no binding uses), in memory only.
        static readonly Keys[] Spare = { Keys.F13, Keys.F14, Keys.F15, Keys.F16, Keys.F17, Keys.F18, Keys.F19, Keys.F20 };

        static bool EnsureKeys() {
            Settings st = Settings.Instance;
            Binding[] all = { st.Left, st.Right, st.Up, st.Down, st.Jump, st.Dash, st.Grab, st.DemoDash,
                              st.Talk, st.Pause, st.Confirm, st.Cancel, st.Journal, st.QuickRestart };
            int next = 0;
            foreach (Binding b in new Binding[] { st.Jump, st.Dash, st.DemoDash }) {
                if (b == null || b.Keyboard == null) {
                    return false;
                }
                while (b.Keyboard.Count < 2 && next < Spare.Length) {
                    Keys k = Spare[next++];
                    bool used = false;
                    foreach (Binding o in all) {
                        if (o != null && o.Keyboard != null && o.Keyboard.Contains(k)) {
                            used = true;
                        }
                    }
                    if (!used) {
                        b.Keyboard.Add(k);
                    }
                }
                if (b.Keyboard.Count < 2) {
                    return false;
                }
            }
            return true;
        }

        void OnEngineUpdate(On.Monocle.Engine.orig_Update orig, Engine self, GameTime gameTime) {
            if (client == null) {
                if (controlled) {
                    DropClient();
                }
                orig(self, gameTime);
                return;
            }
            origUpdate = orig;
            engine = self;
            lastGameTime = gameTime;

            if (pendingFrames > 0 || pendingReset) {
                PacedTick();
                return;
            }

            Stopwatch sw = Stopwatch.StartNew();
            bool any = false;
            while (true) {
                string cmd;
                int wait = controlled ? (any ? 2 : 50) : 0;
                if (!commands.TryTake(out cmd, wait)) {
                    break;
                }
                int sp = cmd.IndexOf(' ');
                if (sp < 0 || cmd.Substring(0, sp) != connId.ToString(CultureInfo.InvariantCulture)) {
                    continue;   // left over from an earlier connection
                }
                cmd = cmd.Substring(sp + 1);
                any = true;
                try {
                    Handle(cmd);
                } catch (Exception e) {
                    Logger.Log(LogLevel.Warn, Tag, "Command failed: " + cmd + "\n" + e);
                    Reply("{\"error\":" + Str(e.GetType().Name + ": " + e.Message) + "}");
                }
                if (client == null || pendingFrames > 0 || pendingReset || sw.ElapsedMilliseconds >= budgetMs) {
                    break;
                }
            }
            if (!controlled) {
                // not attached (or just released): the game runs normally
                orig(self, gameTime);
            }
            // while controlled, the game only advances inside Handle()
        }

        // One game frame per window update, so the game's own 60 Hz loop sets the pace.
        void PacedTick() {
            Frame();
            if (pendingReset) {
                if (ResetSettled() || resetGuard++ > 3000) {
                    pendingReset = false;
                    sawDeath = false;
                    Reply(State());
                }
            } else if (--pendingFrames <= 0) {
                Reply(State());
            }
        }

        void Frame() {
            origUpdate(engine, lastGameTime);
            frames++;
            Level level = Engine.Scene as Level;
            if (level != null) {
                Player p = level.Tracker.GetEntity<Player>();
                if (p != null && p.Dead) {
                    sawDeath = true;
                }
            }
        }

        // ------------------------------------------------------------------ commands

        void Handle(string line) {
            string[] a = line.Trim().Split(new char[] { ' ' }, StringSplitOptions.RemoveEmptyEntries);
            if (a.Length == 0) {
                return;
            }
            switch (a[0]) {
                case "hello":
                    controlled = true;
                    mask = 0;
                    Reply(Hello());
                    break;
                case "step": {
                    // step <mask> <frames>
                    controlled = true;
                    mask = int.Parse(a[1], CultureInfo.InvariantCulture);
                    int n = a.Length > 2 ? int.Parse(a[2], CultureInfo.InvariantCulture) : 1;
                    sawDeath = false;
                    if (paced) {
                        pendingFrames = Math.Max(n, 1);   // PacedTick replies when they are done
                        break;
                    }
                    for (int i = 0; i < n; i++) {
                        Frame();
                    }
                    Reply(State());
                    break;
                }
                case "state":
                    Reply(State());
                    break;
                case "reset": {
                    // reset [area] [room|-] [mode]   mode: fast (default) | full
                    controlled = true;
                    int area = a.Length > 1 ? int.Parse(a[1], CultureInfo.InvariantCulture) : 1;
                    string room = a.Length > 2 && a[2] != "-" ? a[2] : null;
                    bool full = a.Length > 3 && a[3] == "full";
                    ResetBegin(area, room, full);
                    if (paced) {
                        pendingReset = true;              // PacedTick replies when it has settled
                        break;
                    }
                    int guard = 0;
                    while (guard++ < 20000) {
                        Frame();
                        if (!(Engine.Scene is Level)) {
                            Thread.Sleep(1);   // level data loads on a worker thread
                        }
                        if (ResetSettled()) {
                            break;
                        }
                    }
                    sawDeath = false;
                    Reply(State());
                    break;
                }
                case "grid":
                    Reply(Grid());
                    break;
                case "entities":
                    Reply(Entities());
                    break;
                case "rooms":
                    Reply(Rooms());
                    break;
                case "budget":
                    budgetMs = int.Parse(a[1], CultureInfo.InvariantCulture);
                    Reply("{\"ok\":true}");
                    break;
                case "draw":
                    // draw <n>: draw 1 of every n frames while controlled (0 = never)
                    drawEvery = int.Parse(a[1], CultureInfo.InvariantCulture);
                    Reply("{\"ok\":true}");
                    break;
                case "pace":
                    // pace <0|1>: 1 = one frame per window update (normal speed, every frame drawn)
                    paced = a[1] != "0";
                    Reply("{\"ok\":true}");
                    break;
                case "record": {
                    // record <path> starts writing raw gameplay frames; record - stops
                    string path = line.Trim().Substring(6).Trim();
                    StopRecording();
                    if (path != "-" && path.Length > 0) {
                        recFrames = 0;
                        recStream = new FileStream(path, FileMode.Create, FileAccess.Write);
                    }
                    Reply("{\"ok\":true,\"frames\":" + recFrames + "}");
                    break;
                }
                case "save":
                case "load":
                case "clear": {
                    // save|load|clear <slot>: Speedrun Tool savestates (its TAS entry points, no freeze)
                    string slot = a.Length > 1 ? a[1] : "rl";
                    object r = SpeedrunTool(a[0] == "save" ? "SaveStateTas" : a[0] == "load" ? "LoadStateTas" : "ClearStateTas", slot);
                    bool ok = !(r is bool) || (bool) r;
                    if (a[0] == "load") {
                        sawDeath = false;
                    }
                    string st = State();
                    Reply("{\"ok\":" + B(ok) + "," + st.Substring(1));
                    break;
                }
                case "reflect": {
                    // reflect <assembly substring> <type substring>: list matching types and methods
                    StringBuilder sb = new StringBuilder("{\"types\":[");
                    int nt = 0;
                    foreach (Assembly asm in AppDomain.CurrentDomain.GetAssemblies()) {
                        if (asm.GetName().Name.IndexOf(a[1], StringComparison.OrdinalIgnoreCase) < 0) {
                            continue;
                        }
                        Type[] types;
                        try { types = asm.GetTypes(); } catch (ReflectionTypeLoadException e) { types = e.Types; }
                        foreach (Type t in types) {
                            if (t == null || t.FullName == null || t.FullName.IndexOf(a[2], StringComparison.OrdinalIgnoreCase) < 0) {
                                continue;
                            }
                            if (nt++ > 0) sb.Append(',');
                            sb.Append("{\"type\":").Append(Str(t.FullName)).Append(",\"members\":[");
                            int nm = 0;
                            foreach (MemberInfo m in t.GetMembers(BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static | BindingFlags.Instance | BindingFlags.DeclaredOnly)) {
                                if (nm++ > 0) sb.Append(',');
                                MethodBase mb = m as MethodBase;
                                FieldInfo fi = m as FieldInfo;
                                string pre = (mb != null && mb.IsStatic) || (fi != null && fi.IsStatic) ? "static " : "";
                                sb.Append(Str(pre + m.ToString()));
                            }
                            sb.Append("]}");
                        }
                    }
                    Reply(sb.Append("]}").ToString());
                    break;
                }
                case "release":
                    controlled = false;
                    mask = 0;
                    Reply("{\"ok\":true}");
                    break;
                case "close":
                    DropClient();
                    break;
                default:
                    Reply("{\"error\":" + Str("unknown command " + a[0]) + "}");
                    break;
            }
        }

        Type srtSlots;

        object SpeedrunTool(string method, string slot) {
            if (srtSlots == null) {
                foreach (Assembly asm in AppDomain.CurrentDomain.GetAssemblies()) {
                    if (asm.GetName().Name == "SpeedrunTool") {
                        srtSlots = asm.GetType("Celeste.Mod.SpeedrunTool.SaveLoad.SaveSlotsManager");
                    }
                }
                if (srtSlots == null) {
                    throw new InvalidOperationException("Speedrun Tool is not installed");
                }
            }
            MethodInfo m = srtSlots.GetMethod(method, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Static,
                null, new Type[] { typeof(string) }, null);
            if (m == null) {
                throw new InvalidOperationException("Speedrun Tool has no " + method + "(string)");
            }
            return m.Invoke(null, new object[] { slot });
        }

        bool Ready() {
            Level level = Engine.Scene as Level;
            if (level == null || level.Transitioning || level.Paused) {
                return false;
            }
            Player p = level.Tracker.GetEntity<Player>();
            return p != null && !p.Dead && p.InControl;
        }

        void ResetBegin(int area, string room, bool full) {
            mask = 0;
            Level level = Engine.Scene as Level;
            bool sameRoom = level != null && level.Session.Area.ID == area && !level.Completed
                && (room == null || level.Session.Level == room);
            if (full || !sameRoom) {
                if (SaveData.Instance == null) {
                    SaveData.InitializeDebugMode();
                }
                AreaKey key = new AreaKey(area);
                SaveData.Instance.LastArea = key;
                Session session = new Session(key);
                if (room != null && session.MapData.Get(room) != null) {
                    session.Level = room;
                    session.FirstLevel = false;
                }
                Engine.Scene = new LevelLoader(session);
            } else {
                Player p = level.Tracker.GetEntity<Player>();
                if (p != null && !p.Dead) {
                    p.Die(Vector2.Zero, true, false);
                }
            }
            resetGuard = 0;
            resetStable = 0;
        }

        // True once the load / respawn has played out and the player has control.
        bool ResetSettled() {
            if (Engine.Scene is Level && Ready()) {
                return ++resetStable >= 2;
            }
            resetStable = 0;
            return false;
        }

        // ------------------------------------------------------------------ JSON

        static string F(float v) {
            if (float.IsNaN(v) || float.IsInfinity(v)) {
                return "0";
            }
            return v.ToString("R", CultureInfo.InvariantCulture);
        }

        static string B(bool v) {
            return v ? "true" : "false";
        }

        static string Str(string s) {
            if (s == null) {
                return "null";
            }
            StringBuilder sb = new StringBuilder("\"");
            foreach (char c in s) {
                if (c == '"' || c == '\\') {
                    sb.Append('\\').Append(c);
                } else if (c < ' ') {
                    sb.Append(' ');
                } else {
                    sb.Append(c);
                }
            }
            return sb.Append('"').ToString();
        }

        string Hello() {
            Settings st = Settings.Instance;
            bool keysOk = st.Left.Keyboard.Count > 0 && st.Right.Keyboard.Count > 0 && st.Up.Keyboard.Count > 0
                && st.Down.Keyboard.Count > 0 && st.Jump.Keyboard.Count > 0 && st.Dash.Keyboard.Count > 0
                && st.Grab.Keyboard.Count > 0;
            bool extraOk = EnsureKeys();
            return "{\"bridge\":\"CelesteRLBridge\",\"version\":\"0.3.0\",\"keys_ok\":" + B(keysOk)
                + ",\"extra_keys_ok\":" + B(extraOk)
                + ",\"grab_mode\":" + Str(st.GrabMode.ToString()) + "}";
        }

        string State() {
            StringBuilder sb = new StringBuilder(512);
            sb.Append("{\"frames\":").Append(frames);
            Scene scene = Engine.Scene;
            sb.Append(",\"scene\":").Append(Str(scene == null ? "null" : scene.GetType().Name));
            Level level = scene as Level;
            if (level != null) {
                Session s = level.Session;
                Rectangle b = level.Bounds;
                sb.Append(",\"area\":").Append(s.Area.ID);
                sb.Append(",\"room\":").Append(Str(s.Level));
                sb.Append(",\"time\":").Append((s.Time / 10000000.0).ToString("R", CultureInfo.InvariantCulture));
                sb.Append(",\"deaths\":").Append(s.Deaths);
                sb.Append(",\"completed\":").Append(B(level.Completed));
                sb.Append(",\"transitioning\":").Append(B(level.Transitioning));
                sb.Append(",\"cutscene\":").Append(B(level.InCutscene));
                sb.Append(",\"bounds\":[").Append(b.X).Append(',').Append(b.Y).Append(',')
                    .Append(b.Width).Append(',').Append(b.Height).Append(']');
                Player p = level.Tracker.GetEntity<Player>();
                sb.Append(",\"died\":").Append(B(sawDeath || (p != null && p.Dead)));
                sb.Append(",\"breakables\":").Append(Breakables(level));
                if (p != null) {
                    Vector2 pos = p.ExactPosition;
                    bool onGround = onGroundField != null && (bool) onGroundField.GetValue(p);
                    sb.Append(",\"player\":{");
                    sb.Append("\"x\":").Append(F(pos.X));
                    sb.Append(",\"y\":").Append(F(pos.Y));
                    sb.Append(",\"vx\":").Append(F(p.Speed.X));
                    sb.Append(",\"vy\":").Append(F(p.Speed.Y));
                    sb.Append(",\"dashes\":").Append(p.Dashes);
                    sb.Append(",\"max_dashes\":").Append(p.MaxDashes);
                    sb.Append(",\"stamina\":").Append(F(p.Stamina));
                    sb.Append(",\"state\":").Append(p.StateMachine.State);
                    sb.Append(",\"facing\":").Append((int) p.Facing);
                    sb.Append(",\"on_ground\":").Append(B(onGround));
                    sb.Append(",\"ducking\":").Append(B(p.Ducking));
                    sb.Append(",\"dead\":").Append(B(p.Dead));
                    sb.Append(",\"in_control\":").Append(B(p.InControl));
                    sb.Append('}');
                }
            }
            return sb.Append('}').ToString();
        }

        // Solid cells of the current room on the 8 px tile grid, one string per row.
        // rows:  '#' = a Solid covers the cell centre (tiles, crumble blocks, movers...), '.' = free.
        // kinds: what is in each cell, so a planner can tell walls it may pass from walls it may not:
        //   '#' static tiles   'E' other entity solid (gates, barriers...)   '.' free
        //   'D' dash block (breaks when dashed into)   'C' crumble platform   'F' falling block
        //   'M' moving block (zip, swap, move, Kevin, bounce)   'R' dream block (dash through)
        //   'W' fake wall (looks solid, is not)   'J' jump-through platform (one way)
        string Grid() {
            Level level = Engine.Scene as Level;
            if (level == null) {
                return "{\"error\":\"not in a level\"}";
            }
            Rectangle b = level.Bounds;
            int w = (b.Width + 7) / 8, h = (b.Height + 7) / 8;
            char[,] kinds = new char[h, w];
            Grid tiles = level.SolidTiles != null ? level.SolidTiles.Collider as Grid : null;
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    Vector2 c = new Vector2(b.X + x * 8 + 4, b.Y + y * 8 + 4);
                    kinds[y, x] = tiles != null && tiles.Collide(c) ? '#' : '.';
                }
            }
            foreach (Entity e in level.Entities) {
                if (e.Collider == null || e is Player || e is SolidTiles || e is BackgroundTiles) {
                    continue;
                }
                char k = Kind(e);
                if (k == '\0') {
                    continue;
                }
                int x0 = Math.Max(0, (int) Math.Floor((e.Left - b.X) / 8f));
                int y0 = Math.Max(0, (int) Math.Floor((e.Top - b.Y) / 8f));
                int x1 = Math.Min(w - 1, (int) Math.Floor((e.Right - 1 - b.X) / 8f));
                int y1 = Math.Min(h - 1, (int) Math.Floor((e.Bottom - 1 - b.Y) / 8f));
                for (int y = y0; y <= y1; y++) {
                    for (int x = x0; x <= x1; x++) {
                        Vector2 c = new Vector2(b.X + x * 8 + 4, b.Y + y * 8 + 4);
                        // a jump-through is a thin ledge: mark the cell it sits in even if it misses the centre
                        bool hit = k == 'J' || e.Collider.Collide(c);
                        if (hit && (kinds[y, x] == '.' || (kinds[y, x] == 'J' && k != 'J'))) {
                            kinds[y, x] = k;
                        }
                    }
                }
            }
            StringBuilder sb = new StringBuilder(2 * (w * h + 4 * h) + 96);
            sb.Append("{\"room\":").Append(Str(level.Session.Level));
            sb.Append(",\"bounds\":[").Append(b.X).Append(',').Append(b.Y).Append(',')
                .Append(b.Width).Append(',').Append(b.Height).Append("],\"rows\":[");
            for (int y = 0; y < h; y++) {
                if (y > 0) {
                    sb.Append(',');
                }
                sb.Append('"');
                for (int x = 0; x < w; x++) {
                    Vector2 c = new Vector2(b.X + x * 8 + 4, b.Y + y * 8 + 4);
                    sb.Append(level.CollideCheck<Solid>(c) ? '#' : '.');
                }
                sb.Append('"');
            }
            sb.Append("],\"kinds\":[");
            for (int y = 0; y < h; y++) {
                if (y > 0) {
                    sb.Append(',');
                }
                sb.Append('"');
                for (int x = 0; x < w; x++) {
                    sb.Append(kinds[y, x]);
                }
                sb.Append('"');
            }
            return sb.Append("]}").ToString();
        }

        static FieldInfo dashBlockCanDash = typeof(DashBlock).GetField("canDash", BindingFlags.NonPublic | BindingFlags.Instance);

        // Planner class of an entity (see Grid), or '\0' for things that are not walls at all.
        static char Kind(Entity e) {
            string n = e.GetType().Name;
            if (n == "FakeWall") {
                return 'W';
            }
            if (e is JumpThru) {
                return 'J';
            }
            if (!(e is Solid)) {
                return '\0';
            }
            if (e is DashBlock) {
                bool canDash = dashBlockCanDash == null || (bool) dashBlockCanDash.GetValue(e);
                return canDash ? 'D' : 'E';
            }
            switch (n) {
                case "CrumblePlatform":
                    return 'C';
                case "FallingBlock":
                    return 'F';
                case "DreamBlock":
                    return 'R';
                case "ZipMover":
                case "SwapBlock":
                case "MoveBlock":
                case "CrushBlock":
                case "BounceBlock":
                    return 'M';
            }
            return 'E';
        }

        // Number of breakable / dropping solids still standing in the room: dash blocks that are
        // not broken, crumble platforms that are solid, falling blocks that have not started to fall.
        // Changes exactly when the room's passable layout changes, so it can go into a search cell key.
        int Breakables(Level level) {
            int n = 0;
            foreach (Entity e in level.Tracker.GetEntities<Solid>()) {
                if (e is DashBlock) {
                    n++;
                } else if (e is CrumblePlatform) {
                    if (e.Collidable) {
                        n++;
                    }
                } else if (e is FallingBlock) {
                    if (!((FallingBlock) e).Triggered) {
                        n++;
                    }
                }
            }
            return n;
        }

        // Every collidable entity of the current room except the player and the tile grids.
        string Entities() {
            Level level = Engine.Scene as Level;
            if (level == null) {
                return "{\"error\":\"not in a level\"}";
            }
            StringBuilder sb = new StringBuilder(4096);
            sb.Append("{\"room\":").Append(Str(level.Session.Level)).Append(",\"entities\":[");
            int n = 0;
            foreach (Entity e in level.Entities) {
                if (e.Collider == null || e is Player || e is SolidTiles || e is BackgroundTiles) {
                    continue;
                }
                if (n++ > 0) {
                    sb.Append(',');
                }
                sb.Append("{\"type\":").Append(Str(e.GetType().Name));
                sb.Append(",\"x\":").Append(F(e.Left));
                sb.Append(",\"y\":").Append(F(e.Top));
                sb.Append(",\"w\":").Append(F(e.Width));
                sb.Append(",\"h\":").Append(F(e.Height));
                sb.Append(",\"collidable\":").Append(B(e.Collidable));
                char k = Kind(e);
                if (k != '\0') {
                    sb.Append(",\"kind\":\"").Append(k).Append('"');
                }
                Spikes sp = e as Spikes;
                if (sp != null) {
                    sb.Append(",\"dir\":").Append(Str(sp.Direction.ToString()));
                }
                sb.Append('}');
                if (n >= 1000) {
                    break;
                }
            }
            return sb.Append("]}").ToString();
        }

        string Rooms() {
            Level level = Engine.Scene as Level;
            if (level == null) {
                return "{\"error\":\"not in a level\"}";
            }
            StringBuilder sb = new StringBuilder(4096);
            sb.Append("{\"rooms\":[");
            int n = 0;
            foreach (LevelData ld in level.Session.MapData.Levels) {
                if (n++ > 0) {
                    sb.Append(',');
                }
                Rectangle b = ld.Bounds;
                sb.Append("{\"name\":").Append(Str(ld.Name));
                sb.Append(",\"bounds\":[").Append(b.X).Append(',').Append(b.Y).Append(',')
                    .Append(b.Width).Append(',').Append(b.Height).Append("]}");
            }
            return sb.Append("]}").ToString();
        }
    }
}
