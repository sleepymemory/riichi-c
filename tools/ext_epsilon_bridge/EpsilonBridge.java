// Epsilon Prism bridge -- GPL-3.0-or-later (see README.md).
// Directly links against the GPL-3.0 Epsilon engine; kept out of the
// Python process boundary on purpose.
// SPDX-License-Identifier: GPL-3.0-or-later
import com.epsilon.agent.policy.ClientSeat;
import com.epsilon.agent.policy.Policy;
import com.epsilon.agent.policy.PolicyOptions;
import com.epsilon.agent.runtime.Kernels;
import com.epsilon.agent.runtime.Precision;
import com.epsilon.mahjong.action.Action;
import com.epsilon.mahjong.action.Meld;
import com.epsilon.mahjong.client.LiveTable;
import com.epsilon.mahjong.engine.Boundary;
import com.epsilon.mahjong.engine.Decisions;
import com.epsilon.mahjong.engine.DrawOrder;
import com.epsilon.mahjong.engine.Engine;
import com.epsilon.mahjong.engine.RuleWorkspace;
import com.epsilon.mahjong.engine.TurnEvent;
import com.epsilon.mahjong.rules.RoundStart;
import com.epsilon.mahjong.rules.Variant;
import com.epsilon.mahjong.tile.Face;
import com.epsilon.prism.play.Player;
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import java.io.BufferedOutputStream;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.io.PrintStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Line-delimited JSON bridge between a Python MJAI-event driver and Epsilon Prism v4.0's
 * live client (com.epsilon.mahjong.client.LiveTable).
 *
 * <p>Protocol (one JSON object per stdin line, one JSON object per stdout line):
 *
 * <pre>
 * {"cmd":"info"}                         -> {"ok":true,"variant":"TENHOU_4P","seats":4}
 * {"cmd":"event","seat":0,"ev":{...}}    -> {"ok":true}
 * {"cmd":"decide","seat":0}              -> {"ok":true,"action":null | {...}}
 * {"cmd":"close"}                        -> {"ok":true}          (then exits)
 * </pre>
 *
 * <p>This file lives in the separate Epsilon project (GPL-3.0) and is compiled against the
 * Epsilon release jar. It is a standalone process; nothing here is linked into the Python
 * repository. The weights are MIT-licensed (see the Epsilon repository).
 */
public final class EpsilonBridge {

  private static final int MAX_TILES = 4;

  private final Variant variant;
  private final int seats;
  private final Policy policy;
  private final Map<Integer, SeatState> states = new HashMap<>();

  private EpsilonBridge(Variant variant, Policy policy) {
    this.variant = variant;
    this.seats = variant.seats();
    this.policy = policy;
  }

  public static void main(String[] args) throws Exception {
    String model = null;
    for (int i = 0; i < args.length; i++) {
      if ("--model".equals(args[i]) && i + 1 < args.length) {
        model = args[++i];
      } else {
        throw new IllegalArgumentException("unknown argument: " + args[i]);
      }
    }
    if (model == null) {
      throw new IllegalArgumentException("--model is required");
    }
    Player player = Player.parse(model);
    Variant variant = Player.variant(null, player);
    if (variant.seats() != 4) {
      throw new IllegalArgumentException("only four-player Prism models are supported: " + variant);
    }
    Policy policy =
        player.open(
            variant,
            new PolicyOptions("cpu", Precision.FLOAT32, 8, Kernels.EAGER),
            null);
    warmUp(policy);

    EpsilonBridge bridge = new EpsilonBridge(variant, policy);
    BufferedReader in =
        new BufferedReader(new InputStreamReader(System.in, StandardCharsets.UTF_8));
    PrintStream out =
        new PrintStream(new BufferedOutputStream(System.out, 1 << 16), false, "UTF-8");
    String line;
    while ((line = in.readLine()) != null) {
      line = line.trim();
      if (line.isEmpty()) {
        continue;
      }
      JsonObject resp;
      boolean close = false;
      try {
        JsonObject req = JsonParser.parseString(line).getAsJsonObject();
        close = "close".equals(req.has("cmd") ? req.get("cmd").getAsString() : "");
        resp = bridge.handle(req);
      } catch (Throwable t) {
        resp = new JsonObject();
        resp.addProperty("ok", false);
        resp.addProperty("error", t.toString());
        t.printStackTrace(System.err);
      }
      out.println(resp);
      out.flush();
      if (close) {
        break;
      }
    }
    policy.close();
  }

  private static void warmUp(Policy policy) {
    Engine engine = new Engine(policy.variant());
    RuleWorkspace workspace = new RuleWorkspace(policy.variant());
    engine.startGame(0L, DrawOrder.SEAT_STREAMS);
    if (engine.advance(workspace) != Boundary.DECISIONS) {
      throw new IllegalStateException("warm-up game did not reach a decision");
    }
    Decisions decisions = engine.decisions();
    new ClientSeat(policy).decide(engine.view(decisions.seat(0)), decisions, 0);
  }

  private JsonObject handle(JsonObject req) {
    String cmd = req.has("cmd") ? req.get("cmd").getAsString() : "";
    switch (cmd) {
      case "info": {
        JsonObject resp = ok();
        resp.addProperty("variant", variant.name());
        resp.addProperty("seats", seats);
        return resp;
      }
      case "event": {
        int seat = req.get("seat").getAsInt();
        SeatState state = state(seat);
        state.apply(req.getAsJsonObject("ev"));
        return ok();
      }
      case "decide": {
        int seat = req.get("seat").getAsInt();
        return state(seat).decide();
      }
      case "close":
        return ok();
      default:
        throw new IllegalArgumentException("unknown cmd: " + cmd);
    }
  }

  private SeatState state(int seat) {
    if (seat < 0 || seat >= seats) {
      throw new IllegalArgumentException("seat out of range: " + seat);
    }
    return states.computeIfAbsent(
        seat, s -> new SeatState(variant, s, new ClientSeat(policy)));
  }

  private static JsonObject ok() {
    JsonObject resp = new JsonObject();
    resp.addProperty("ok", true);
    return resp;
  }

  /** One seat's view: its LiveTable plus the physical ids allocated to known tiles. */
  private static final class SeatState {
    private final Variant variant;
    private final int seats;
    private final int seat;
    private final LiveTable live;
    private final int[] used = new int[34];
    private final ArrayList<Integer> hand = new ArrayList<>();

    private String pendingType = "";
    private int[] pendingTiles = new int[0];
    private boolean pendingTsumogiri;

    SeatState(Variant variant, int seat, ClientSeat decider) {
      this.variant = variant;
      this.seats = variant.seats();
      this.seat = seat;
      this.live = new LiveTable(variant, seat, decider);
    }

    void apply(JsonObject ev) {
      String type = ev.get("type").getAsString();
      switch (type) {
        case "start_game":
        case "end_game":
        case "end_kyoku":
        case "ryukyoku":
        case "hora":
          return;
        case "start_kyoku":
          startKyoku(ev);
          return;
        case "tsumo":
          onTsumo(ev);
          return;
        case "dahai":
          onDahai(ev);
          return;
        case "reach":
          live.declareRiichi(ev.get("actor").getAsInt());
          return;
        case "reach_accepted":
          live.acceptRiichi(ev.get("actor").getAsInt());
          return;
        case "chi":
          onCall(ev, Meld.Type.CHI);
          return;
        case "pon":
          onCall(ev, Meld.Type.PON);
          return;
        case "daiminkan":
          onCall(ev, Meld.Type.DAIMINKAN);
          return;
        case "ankan":
          onAnkan(ev);
          return;
        case "kakan":
          onKakan(ev);
          return;
        case "dora":
          onDora(ev);
          return;
        case "nuki":
          onNuki(ev);
          return;
        default:
          System.err.println("EpsilonBridge: ignoring event type " + type);
      }
    }

    private void startKyoku(JsonObject ev) {
      Arrays.fill(used, 0);
      hand.clear();
      clearPending();
      int bakaze = switch (ev.get("bakaze").getAsString()) {
        case "E" -> 0;
        case "S" -> 1;
        case "W" -> 2;
        case "N" -> 3;
        default -> throw new IllegalArgumentException("bad bakaze: " + ev.get("bakaze"));
      };
      int kyoku = ev.get("kyoku").getAsInt();
      int round = bakaze * seats + (kyoku - 1);
      int honba = ev.has("honba") ? ev.get("honba").getAsInt() : 0;
      int kyotaku = ev.has("kyotaku") ? ev.get("kyotaku").getAsInt() : 0;
      JsonArray scoreArray = ev.getAsJsonArray("scores");
      int[] scores = new int[seats];
      for (int i = 0; i < seats; i++) {
        scores[i] = scoreArray.get(i).getAsInt();
      }
      JsonArray tehais = ev.getAsJsonArray("tehais");
      JsonArray own = tehais.get(seat).getAsJsonArray();
      int[] ownHand = new int[own.size()];
      for (int i = 0; i < own.size(); i++) {
        int id = alloc(Face.parse(own.get(i).getAsString()));
        ownHand[i] = id;
        hand.add(id);
      }
      int indicator = alloc(Face.parse(ev.get("dora_marker").getAsString()));
      live.startRound(new RoundStart(variant, round, honba, kyotaku, scores), ownHand, indicator);
    }

    private void onTsumo(JsonObject ev) {
      int actor = ev.get("actor").getAsInt();
      if (actor == seat) {
        int id = alloc(Face.parse(ev.get("pai").getAsString()));
        hand.add(id);
        live.draw(actor, id);
      } else {
        live.draw(actor, TurnEvent.NONE);
      }
    }

    private void onDahai(JsonObject ev) {
      int actor = ev.get("actor").getAsInt();
      Face face = Face.parse(ev.get("pai").getAsString());
      boolean tsumogiri = ev.has("tsumogiri") && ev.get("tsumogiri").getAsBoolean();
      int tile;
      if (actor == seat) {
        boolean usePending =
            ("DAHAI".equals(pendingType) || "RIICHI_DAHAI".equals(pendingType))
                && pendingTiles.length > 0
                && matches(pendingTiles[0], face);
        if (usePending) {
          tile = pendingTiles[0];
          tsumogiri = pendingTsumogiri;
        } else {
          tile = findDiscard(face, tsumogiri);
        }
        removeId(tile);
        clearPending();
      } else {
        tile = alloc(face);
      }
      live.discard(actor, tile, tsumogiri);
    }

    private void onCall(JsonObject ev, Meld.Type type) {
      int actor = ev.get("actor").getAsInt();
      int target = ev.get("target").getAsInt();
      Face called = Face.parse(ev.get("pai").getAsString());
      List<Face> consumed = new ArrayList<>();
      for (JsonElement e : ev.getAsJsonArray("consumed")) {
        consumed.add(Face.parse(e.getAsString()));
      }
      Meld meld = Meld.call(type, Meld.RelativeSource.of(actor, target, seats), called, consumed);
      live.call(actor, meld.id());
      if (actor == seat) {
        if (type.name().equals(pendingType) && pendingTiles.length > 0) {
          removeIds(pendingTiles);
        } else {
          for (Face f : consumed) {
            toHand(f);
          }
        }
        clearPending();
      }
    }

    private void onAnkan(JsonObject ev) {
      int actor = ev.get("actor").getAsInt();
      Face first = Face.parse(ev.getAsJsonArray("consumed").get(0).getAsString());
      live.closedKan(actor, first.kind());
      if (actor == seat) {
        if ("ANKAN".equals(pendingType) && pendingTiles.length > 0) {
          removeIds(pendingTiles);
        } else {
          for (JsonElement e : ev.getAsJsonArray("consumed")) {
            toHand(Face.parse(e.getAsString()));
          }
        }
        clearPending();
      }
    }

    private void onKakan(JsonObject ev) {
      int actor = ev.get("actor").getAsInt();
      Face face = Face.parse(ev.get("pai").getAsString());
      live.addedKan(actor, face.kind());
      if (actor == seat) {
        if ("KAKAN".equals(pendingType) && pendingTiles.length > 0) {
          removeIds(pendingTiles);
        } else {
          toHand(face);
        }
        clearPending();
      }
    }

    private void onDora(JsonObject ev) {
      Face face = Face.parse(ev.get("dora_marker").getAsString());
      live.dora(alloc(face));
    }

    private void onNuki(JsonObject ev) {
      int actor = ev.get("actor").getAsInt();
      int tile;
      if (actor == seat && "NUKI".equals(pendingType) && pendingTiles.length > 0) {
        tile = pendingTiles[0];
        removeId(tile);
        clearPending();
      } else if (actor == seat) {
        tile = toHand(Face.parse(ev.get("pai").getAsString()));
      } else {
        tile = alloc(Face.parse(ev.get("pai").getAsString()));
      }
      live.nuki(actor, tile);
    }

    JsonObject decide() {
      int code = live.decide(c -> true);
      JsonObject resp = ok();
      if (code == LiveTable.NO_DECISION) {
        clearPending();
        resp.add("action", JsonNull.INSTANCE);
        return resp;
      }
      Action action = Action.of(code);
      int[] out = new int[MAX_TILES];
      int n = live.tiles(code, out);
      pendingType = action.type().name();
      pendingTiles = Arrays.copyOf(out, n);
      pendingTsumogiri = action.selection().tsumogiri();

      JsonObject a = new JsonObject();
      a.addProperty("code", code);
      a.addProperty("type", pendingType);
      a.addProperty("tile", action.tile());
      a.addProperty("base", action.base());
      a.addProperty("red", action.selection().red());
      a.addProperty("tsumogiri", pendingTsumogiri);
      a.addProperty("selection", action.selection().name());
      JsonArray tileIds = new JsonArray();
      JsonArray tileFaces = new JsonArray();
      for (int i = 0; i < n; i++) {
        tileIds.add(pendingTiles[i]);
        tileFaces.add(faceOf(pendingTiles[i]).mjai());
      }
      a.add("tiles", tileIds);
      a.add("faces", tileFaces);
      resp.add("action", a);
      return resp;
    }

    private Face faceOf(int id) {
      return Face.of(id / 4, variant.tiles().red(id));
    }

    private boolean matches(int id, Face face) {
      return id / 4 == face.kind() && variant.tiles().red(id) == face.red();
    }

    /** Allocate a physical copy of the given face that has not been accounted for yet. */
    private int alloc(Face face) {
      int kind = face.kind();
      for (int copy = 0; copy < 4; copy++) {
        int id = kind * 4 + copy;
        if ((used[kind] & (1 << copy)) != 0) {
          continue;
        }
        if (variant.tiles().red(id) != face.red()) {
          continue;
        }
        used[kind] |= 1 << copy;
        return id;
      }
      throw new IllegalStateException(
          "no free physical copy for " + face.mjai() + " (used mask "
              + Integer.toBinaryString(used[kind]) + ")");
    }

    private int findDiscard(Face face, boolean tsumogiri) {
      if (tsumogiri && live.drawn() != TurnEvent.NONE && matches(live.drawn(), face)) {
        return live.drawn();
      }
      for (int id : hand) {
        if (matches(id, face)) {
          return id;
        }
      }
      throw new IllegalStateException("own discard " + face.mjai() + " is not in tracked hand");
    }

    private void removeId(int id) {
      if (!hand.remove(Integer.valueOf(id))) {
        System.err.println("EpsilonBridge: seat " + seat + " tile " + id + " not in hand");
      }
    }

    private void removeIds(int[] ids) {
      for (int id : ids) {
        removeId(id);
      }
    }

    /** Remove a matching tile from the tracked hand and return its id. */
    private int toHand(Face face) {
      for (int i = 0; i < hand.size(); i++) {
        if (matches(hand.get(i), face)) {
          return hand.remove(i);
        }
      }
      throw new IllegalStateException(
          "seat " + seat + " has no " + face.mjai() + " to remove (hand " + hand.size() + ")");
    }

    private void clearPending() {
      pendingType = "";
      pendingTiles = new int[0];
      pendingTsumogiri = false;
    }
  }
}
