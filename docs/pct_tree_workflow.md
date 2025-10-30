# PCT æ ‘åŠ¨æ€ç®¡ç†ä¸Žæç¤ºè¯ç”ŸæˆæŒ‡å—

æœ¬æ–‡æ¡£ä»‹ç»å¦‚ä½•ä½¿ç”¨ `pct_tree_manager.py` è„šæœ¬ï¼Œåœ¨å·¥ç¨‹å†…åŠ¨æ€ç»´æŠ¤ PCT å†³ç­–æ ‘ï¼Œå¹¶è‡ªåŠ¨ç”Ÿæˆä¸Žäº”ä¸ªå±‚çº§æç¤ºè¯ï¼ˆ`pct_L0.txt` ~ `pct_L4.txt`ï¼‰é…å¥—çš„ä¸Šä¸‹æ–‡ã€‚

## 1. åˆå§‹åŒ–ä¸ŽåŸºæœ¬æ¦‚å¿µ

è„šæœ¬é»˜è®¤ä½¿ç”¨ `pct_tree/state.json` ä½œä¸ºå­˜å‚¨ã€‚æ¯ä¸ªèŠ‚ç‚¹åŒ…å«ä»¥ä¸‹å…³é”®å­—æ®µï¼š

| å­—æ®µ             | è¯´æ˜Ž                                                                 |
|------------------|----------------------------------------------------------------------|
| `id`             | èŠ‚ç‚¹å”¯ä¸€æ ‡è¯†ï¼ˆå¦‚ `L2-clip`ï¼‰                                         |
| `level`          | æ‰€åœ¨å±‚çº§ï¼ˆ`L0`~`L4`ï¼‰                                                 |
| `parent`         | çˆ¶èŠ‚ç‚¹ idï¼ˆæ ¹èŠ‚ç‚¹ä¸º `null`ï¼‰                                         |
| `children`       | å­èŠ‚ç‚¹ id åˆ—è¡¨                                                       |
| `description`    | æœ¬èŠ‚ç‚¹ä¿®æ”¹å†…å®¹çš„æ–‡å­—æ‘˜è¦                                             |
| `caption_path`   | å¯¹åº” `caption_output.json` æ–‡ä»¶è·¯å¾„                                   |
| `plot_helpers`   | ç»˜å›¾è„šæœ¬åˆ—è¡¨ï¼ˆå«è·¯å¾„ã€çŠ¶æ€ã€æŠ¥é”™ç­‰ï¼‰                                 |
| `status/error`   | èŠ‚ç‚¹å¯ç”¨æ€§ä¸Žé”™è¯¯ä¿¡æ¯ï¼ˆç”¨äºŽæ ‡æ³¨å¤±è´¥åˆ†æ”¯ï¼‰                             |

> **æç¤º**ï¼šè„šæœ¬ä¼šè‡ªåŠ¨è§£æžç›¸å¯¹è·¯å¾„ã€‚è‹¥è·¯å¾„æ—¢ä¸ç›¸å¯¹ `pct_tree/state.json`ï¼Œä¹Ÿä¸ç›¸å¯¹å½“å‰å·¥ä½œç›®å½•å­˜åœ¨ï¼Œè¯·ä½¿ç”¨ç»å¯¹è·¯å¾„ã€‚

## 2. æ·»åŠ æˆ–æ›´æ–°èŠ‚ç‚¹

```powershell
python -X utf8 pct_tree_manager.py add-node ^
  --id L2-clip ^
  --level L2 ^
  --parent L1-font8 ^
  --description "ä¸ºè‰²å¸¦è®¾ç½® clip [-4, 4]" ^
  --caption logs/review_runs/â€¦/caption_output.json ^
  --plot logs/review_runs/â€¦/plot_outputs/heatmap_viability_plot.py
```

- `--plot` å¯é‡å¤ï¼Œç”¨äºŽå¢žåŠ å¤šä¸ªè„šæœ¬ã€‚
- `--failed-plot path[:error]` ç”¨äºŽç™»è®°ç”Ÿæˆå¤±è´¥çš„è„šæœ¬ã€‚
- `--status failed --error "LLM è¿”å›ž..."` å¯æ ‡è®°èŠ‚ç‚¹æ•´ä½“å¤±è´¥ã€‚

è„šæœ¬ä¼šè‡ªåŠ¨ç»´æŠ¤çˆ¶å­å…³ç³»ï¼Œå¯å¤šæ¬¡è°ƒç”¨æ›´æ–°å­—æ®µã€‚

## 3. æŸ¥çœ‹å½“å‰æ ‘ç»“æž„

```powershell
python -X utf8 pct_tree_manager.py show
```

è¾“å‡ºç¤ºä¾‹ï¼š

```
- L0-root [L0] (available) åŽŸå§‹caption
  - L1-font8 [L1] (available) å­—ä½“è°ƒæ•´ä¸º8pt
    - L2-clip [L2] (available) ä¸ºè‰²å¸¦å¢žåŠ clip
      - L3-axis-range [L3] (available) è°ƒæ•´è‰²å¸¦æ ‡ç­¾ä¸Žtick
        - L4-label-finesse [L4] (available) æ ‡ç­¾ã€åˆ»åº¦å¾®è°ƒ
          - L0-ready [L0] (available) æœ€ç»ˆç¡®è®¤ç‰ˆæœ¬
  - L1-density-tweak [L1] (available) æé«˜DPIå¹¶å¾®è°ƒå­—ä½“
```

å¦‚éœ€ä»…å¯¼å‡ºéƒ¨åˆ†èŠ‚ç‚¹åŽç»­ promptï¼Œå¯å°† id è®°å½•ä¸‹æ¥ã€‚

## 4. è‡ªåŠ¨ç”Ÿæˆæç¤ºè¯ä¸Šä¸‹æ–‡

```powershell
python -X utf8 pct_tree_manager.py generate-prompts --output prompts
```

- è„šæœ¬ä¼šæ ¹æ®èŠ‚ç‚¹ `level` é€‰æ‹©å¯¹åº”æ¨¡æ¿ï¼ˆ`pct_L*.txt`ï¼‰ï¼›
- å¹¶åœ¨æ¨¡æ¿åŽé™„åŠ  `ä¸Šä¸‹æ–‡æ•°æ®` JSONï¼ŒåŒ…æ‹¬çˆ¶èŠ‚ç‚¹ã€å­èŠ‚ç‚¹ã€å½“å‰ `caption_output`ã€ç»˜å›¾è„šæœ¬ä¸Žç»Ÿä¸€ diff ç­‰ä¿¡æ¯ï¼›
- å¯ä»¥é€šè¿‡ `--node L3-axis-range` å•ç‹¬ç”ŸæˆæŸä¸€èŠ‚ç‚¹ã€‚

ç¤ºä¾‹è¾“å‡ºæ–‡ä»¶ `prompts/L3-axis-range.txt` ç»“æž„å¦‚ä¸‹ï¼š

```
<æ¨¡æ¿å†…å®¹â€¦>

ä¸Šä¸‹æ–‡æ•°æ®ï¼š
{
  "çˆ¶èŠ‚ç‚¹": {...},
  "å­èŠ‚ç‚¹": [...],
  "å½“å‰ caption_output": {...},
  "å½“å‰ plot_helpers": [...]
}
```

ç”ŸæˆåŽå³å¯è°ƒç”¨ `call_llm.py`ï¼š

```powershell
python -X utf8 call_llm.py --env-file .env --prompt-file prompts/L3-axis-range.txt
```

## 5. ç¤ºä¾‹æ•°æ®

- `temp_data/` ç›®å½•ä¸­å±•ç¤ºäº†ä¸€å¥—ç¤ºä¾‹ï¼šä¸åŒå±‚çº§ä¸‹çš„ `caption_output`ã€ç»˜å›¾è„šæœ¬ä»¥åŠ diffã€‚
- è¿è¡Œä»¥ä¸‹å‘½ä»¤å¯å¤çŽ°æ–‡æ¡£ä¸­çš„æ ‘ä¸Žæç¤ºè¯ï¼š

```powershell
python -X utf8 generate_prompt_data.py
python -X utf8 build_prompts.py      # ç”Ÿæˆä¸´æ—¶ä¸Šä¸‹æ–‡

# åˆ©ç”¨ç¤ºä¾‹æ•°æ®å†™å…¥ PCT æ ‘
python -X utf8 pct_tree_manager.py add-node --id L0-root --level L0 --description "åŽŸå§‹caption" --caption logs/review_runs/review_batch_20251013T213358Z/caption_output.json
python -X utf8 pct_tree_manager.py add-node --id L1-font8 --level L1 --parent L0-root --description "å­—ä½“è°ƒæ•´ä¸º8pt" --caption temp_data/cap_L1.json
python -X utf8 pct_tree_manager.py add-node --id L1-density-tweak --level L1 --parent L0-root --description "æé«˜DPIå¹¶å¾®è°ƒå­—ä½“" --caption temp_data/cap_L0_child2.json
python -X utf8 pct_tree_manager.py add-node --id L2-clip --level L2 --parent L1-font8 --description "ä¸ºè‰²å¸¦å¢žåŠ clip" --caption temp_data/cap_L2.json --plot temp_data/plot_base.py
python -X utf8 pct_tree_manager.py add-node --id L3-axis-range --level L3 --parent L2-clip --description "è°ƒæ•´è‰²å¸¦æ ‡ç­¾ä¸Žtick" --caption temp_data/cap_L2.json --plot temp_data/plot_L3.py
python -X utf8 pct_tree_manager.py add-node --id L4-label-finesse --level L4 --parent L3-axis-range --description "æ ‡ç­¾ã€åˆ»åº¦å¾®è°ƒ" --caption temp_data/cap_L2_child.json --plot temp_data/plot_L4.py
python -X utf8 pct_tree_manager.py add-node --id L0-ready --level L0 --parent L4-label-finesse --description "æœ€ç»ˆç¡®è®¤ç‰ˆæœ¬" --caption temp_data/cap_L2_child.json --plot temp_data/plot_final.py
```

ç„¶åŽæ‰§è¡Œ `generate-prompts` å³å¯äº§å‡ºå®Œæ•´çš„äº”çº§æç¤ºè¯ç¤ºä¾‹ã€‚

## 6. è‡ªåŠ¨æ‰§è¡Œ reviewer å»ºè®®

è‹¥ reviewer è¾“å‡º JSON å½¢å¦‚ï¼š
```json
{
  "target_node": "L3-axis-range",
  "caption_change": [
    {"path": "visualizations[0].scales.color.clip", "new_value": [-4, 4]}
  ],
  "plot_diffs": []
}
```

å¯ä»¥å€ŸåŠ© `apply_reviewer.py` è‡ªåŠ¨å®Œæˆ caption è¡¥ä¸ã€é‡è·‘ selection/plotï¼Œå¹¶æŠŠ artefact å›žå†™è‡³ `pct_tree/state.json`ï¼š

```powershell
python -X utf8 apply_reviewer.py L1-font8 reviewer_output.json fig_b/cleaned_...csv .env pct_tree/state.json `
  --selection-template agents/templates/tmp2.txt `
  --plot-template agents/templates/tmp3.txt
```

è„šæœ¬ä¼šï¼š
1. è‹¥ `caption_change` éžç©ºï¼ŒåŸºäºŽåŽŸ JSON æ‰“è¡¥ä¸ï¼Œå¹¶åœ¨æ–°çš„ run_dir ä¸‹é‡è·‘ selection + plot agentï¼›
2. è‹¥ä»… `plot_diffs` éžç©ºï¼Œåˆ™åœ¨æ–°çš„ run_dir ä¸­å¤åˆ¶åŽŸç»˜å›¾è„šæœ¬ï¼Œåº”ç”¨ç»Ÿä¸€ diffï¼Œå¹¶å°è¯•é‡æ–°æ¸²æŸ“å›¾åƒï¼›
3. æ›´æ–° `pct_tree/state.json` çš„å¯¹åº”èŠ‚ç‚¹ï¼ˆcaption_pathã€plot_helpersã€meta ç­‰ï¼‰ï¼Œå¹¶è¿”å›žç”Ÿæˆ artefact çš„è·¯å¾„ã€‚

> åœ¨æ ‘èŠ‚ç‚¹çš„ `meta` å­—æ®µä¸­å¯è®°å½• `final_data_path`ï¼Œæ–¹ä¾¿æ¸²æŸ“ç»˜å›¾è„šæœ¬æ—¶è¯»å–æ•°æ®æºã€‚

åº”ç”¨å®ŒæˆåŽï¼Œå¯å†æ¬¡è¿è¡Œ `generate-prompts`ï¼Œè®©ä¸‹ä¸€è½® reviewer èŽ·å¾—æœ€æ–°ä¸Šä¸‹æ–‡ã€‚

## 6. å¸¸è§é—®é¢˜

1. **å­—ç¬¦ç¼–ç æŠ¥é”™**ï¼šè‹¥åœ¨ Windows æŽ§åˆ¶å°è¿è¡Œï¼ŒæŽ¨èä½¿ç”¨ `python -X utf8 ...`ï¼Œæˆ–è®¾ç½®çŽ¯å¢ƒå˜é‡ `PYTHONUTF8=1`ã€‚
2. **è·¯å¾„è§£æžå¤±è´¥**ï¼šè„šæœ¬ä¼šå°è¯•æŒ‰ `state.json` æ‰€åœ¨ç›®å½•ã€å½“å‰å·¥ä½œç›®å½•ä¸¤ç§æ–¹å¼è§£æžç›¸å¯¹è·¯å¾„ï¼›å¦‚ä»æç¤ºç¼ºå¤±ï¼Œè¯·ä½¿ç”¨ç»å¯¹è·¯å¾„ã€‚
3. **diff ä¸ºç©º**ï¼šç¡®ä¿çˆ¶å­èŠ‚ç‚¹å¼•ç”¨çš„æ˜¯åŒä¸€é€»è¾‘è„šæœ¬ï¼ˆä¾‹å¦‚åŒåæ–‡ä»¶çš„ä¸åŒç‰ˆæœ¬ï¼‰ã€‚è‹¥å¿…é¡»ä½¿ç”¨ä¸åŒæ–‡ä»¶åï¼Œè„šæœ¬ä¼š fallback åˆ°çˆ¶èŠ‚ç‚¹çš„é¦–ä¸ªè„šæœ¬è¿›è¡Œæ¯”å¯¹ã€‚

## 7. ä¸‹ä¸€æ­¥

- å¯ä»¥æŠŠ LLM è¿”å›žçš„ JSON è§£æžåŽï¼Œå†æ¬¡è°ƒç”¨ `add-node`ï¼Œå®žçŽ°â€œè¯„å®¡ç»“æžœé©±åŠ¨â€çš„åŠ¨æ€æ‰©å±•ã€‚
- è‹¥è¦ä¸Žæ—¥å¿—è‡ªåŠ¨å¯¹æŽ¥ï¼Œå¯åœ¨è¿è¡Œ pipeline åŽï¼Œç›´æŽ¥ç”¨æ–°ç”Ÿæˆçš„ caption/plot è¿½åŠ åˆ°æ ‘ä¸­ï¼Œå†è°ƒç”¨ `generate-prompts`ã€‚

