// 雀魂网页版控制台脚本：导出一局牌谱为 JSON（下载到浏览器默认下载目录）
// 用法：登录 https://game.maj-soul.com/1/ 后按 F12 → Console → 整段粘贴 → 回车。
// 默认导出下面这局；要导别的局就改 UUID（牌谱链接里 ?paipu= 后面那段，去掉 _a 后缀也行）。
// 依据 wikiwiki「牌譜をファイルに保存するにゃ」的官方 Protobuf 流程。

const PAIPU_UUID = "261213-03dc86a1-d2ed-4f91-aec9-99f9a6ee6c64_a220048440";

function exportPaipu(uuid = PAIPU_UUID) {
  uuid = uuid.replace(/^.*paipu=/, "").replace(/_a.*$/, "");
  const pbWrapper = net.ProtobufManager.lookupType(".lq.Wrapper");
  const pbGameDetailRecords = net.ProtobufManager.lookupType(".lq.GameDetailRecords");

  function parseRecords(gdr, json) {
    if (gdr.version === 0) {
      for (const i in gdr.records) {
        const rec = pbWrapper.decode(gdr.records[i]);
        const pb = net.ProtobufManager.lookupType(rec.name);
        json.records[i] = { name: rec.name, data: JSON.parse(JSON.stringify(pb.decode(rec.data))) };
      }
    } else if (gdr.version === 210715) {
      for (const i in gdr.actions) {
        if (gdr.actions[i].type === 1) {
          const rec = pbWrapper.decode(gdr.actions[i].result);
          const pb = net.ProtobufManager.lookupType(rec.name);
          json.actions[i].result = { name: rec.name, data: JSON.parse(JSON.stringify(pb.decode(rec.data))) };
        }
      }
    } else {
      throw new Error("unknown GameDetailRecords version: " + gdr.version);
    }
    return json;
  }

  async function fetchBytes(url) {
    const r = await fetch(url);
    return new Uint8Array(await r.arrayBuffer());
  }

  app.NetAgent.sendReq2Lobby(
    "Lobby",
    "fetchGameRecord",
    { game_uuid: uuid, client_version_string: GameMgr.Inst.getClientVersion() },
    async (err, gameRecord) => {
      try {
        if (err) throw err;
        if (!gameRecord.data) gameRecord.data = await fetchBytes(gameRecord.data_url);
        const wrapper = pbWrapper.decode(gameRecord.data);
        const gdr = pbGameDetailRecords.decode(wrapper.data);
        const json = JSON.parse(JSON.stringify(gdr));
        gameRecord.data = "";
        const out = JSON.parse(JSON.stringify(gameRecord));
        out.data = { name: wrapper.name, data: parseRecords(gdr, json) };
        const a = document.createElement("a");
        a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, " ")], { type: "text/plain" }));
        a.download = "majsoul_paipu_" + uuid + ".json";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        console.log("saved:", a.download);
      } catch (e) {
        console.error("paipu export failed:", e);
        alert("导出失败: " + e);
      }
    },
  );
}

exportPaipu();
