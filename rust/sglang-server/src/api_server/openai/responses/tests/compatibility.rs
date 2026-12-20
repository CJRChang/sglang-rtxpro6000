use super::*;

#[test]
fn named_context_is_not_attached_to_the_previous_tool_call() {
    let turns = messages(json!({"input":[
        {"type":"function_call","name":"shell","call_id":"actual","arguments":"{}"},
        {"type":"function_call_output","id":"fco_file","name":"selected_file","namespace":"agent","output":"selection"},
        {"type":"function_call_output","id":"fco_any","name":"workspace","output":"note"},
        {"type":"function_call_output","id":"fco_result","call_id":"actual","output":"result"}
    ]}));
    assert_eq!(
        turns[1],
        json!({"role":"tool","tool_call_id":"fco_file","content":"selection"})
    );
    assert_eq!(
        turns[2],
        json!({"role":"tool","tool_call_id":"fco_any","content":"note"})
    );
    assert_eq!(turns[3]["tool_call_id"], "actual");
}

#[test]
fn agent_messages_remain_attributed_untrusted_text() {
    let turns = messages(json!({"input":[
        {"type":"agent_message","author":"alice","recipient":"bob","content":[
            {"type":"input_text","text":"one"},{"type":"input_text","text":"two"}]},
        {"type":"agent_message","agent":{"agent_name":"carol"},"content":[{"type":"input_text","text":"three"}]}
    ]}));
    assert_eq!(
        turns[0],
        json!({"role":"user","content":"[agent message from alice to bob]\none\ntwo"})
    );
    assert_eq!(
        turns[1],
        json!({"role":"user","content":"[agent message from carol]\nthree"})
    );
}

#[test]
fn inline_inventory_rebinds_one_leaf_and_stays_at_its_turn() {
    let request = json!({
        "input":[{"role":"user","content":"before"},
            {"type":"additional_tools","tools":[{"type":"namespace","name":"mcp","tools":[
                {"type":"function","name":"search","description":"new schema"}]}]},
            {"type":"additional_tools","tools":[]},
            {"role":"user","content":"after"}],
        "tools":[{"type":"namespace","name":"mcp","tools":[
            {"type":"function","name":"search","description":"old schema"},
            {"type":"function","name":"list"}]}],
        "tool_choice":{"type":"function","namespace":"mcp","name":"search"}
    });
    let turn =
        plan(&app_state(senders()), &request).unwrap_or_else(|err| panic!("{}", err.message));
    let chat = serde_json::to_value(&turn.chat).unwrap();
    assert_eq!(chat["tools"].as_array().unwrap().len(), 2);
    assert!(
        chat["tools"][0]["function"]["description"]
            .as_str()
            .unwrap()
            .contains("new schema")
    );
    assert_eq!(chat["tools"][1]["function"]["name"], "mcp__list");
    assert_eq!(chat["messages"][0]["content"], "before");
    assert!(
        chat["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("new schema")
    );
    assert_eq!(chat["messages"][2]["content"], "Additional tools:\n[]");
    assert_eq!(chat["messages"][3]["content"], "after");
    assert_eq!(turn.echo["tools"], request["tools"]);
    assert_eq!(turn.echo["tool_choice"], request["tool_choice"]);
}

#[test]
fn inline_only_tool_is_callable_with_its_original_name() {
    let request = json!({"input":[{"type":"additional_tools","tools":[
        {"type":"custom","name":"apply_patch"}]},{"role":"user","content":"patch"}],
        "tool_choice":{"type":"custom","name":"apply_patch"}});
    let turn =
        plan(&app_state(senders()), &request).unwrap_or_else(|err| panic!("{}", err.message));
    assert!(turn.identities.is_custom("apply_patch"));
    assert_eq!(turn.chat.tools.as_ref().unwrap().len(), 1);
}

#[test]
fn images_survive_in_user_and_tool_parts_in_order() {
    let photo = "data:image/png;base64,YWJj";
    let mut input = json!({"input":[
        {"type":"message","role":"user","content":[{"type":"input_text","text":"see"},
           {"type":"input_image","image_url":photo,"detail":"high"}]},
        {"type":"function_call","name":"view_image","call_id":"image","arguments":"{}"},
        {"type":"function_call_output","call_id":"image","output":[
            {"type":"input_text","text":"left"},{"type":"input_image","image_url":photo},{"type":"input_text","text":"right"}]}
    ]});
    let turns = messages(input.clone());
    assert_eq!(turns[0]["content"][1]["image_url"]["url"], photo);
    assert_eq!(turns[2]["content"][0]["text"], "left");
    assert_eq!(turns[2]["content"][1]["image_url"]["url"], photo);
    assert_eq!(turns[2]["content"][2]["text"], "right");
    assert_eq!(turns[2]["tool_call_id"], "image");
    input["input"][0]["role"] = json!("developer");
    assert!(chat_messages(&input, &identities(&input)).is_err());
}

#[test]
fn malformed_histories_still_fail_before_submit() {
    for item in [
        json!({"type":"function_call_output","id":"fco_unbound","output":"orphan"}),
        json!({"type":"function_call_output","name":"file","id":"fco_x","call_id":null,"output":"bad"}),
        json!({"type":"additional_tools"}),
        json!({"type":"additional_tools","tools":[{"type":"function","name":"a"},{"type":"function","name":"a"}]}),
        json!({"type":"additional_tools","tools":[{"type":"web_search"}]}),
        json!({"type":"agent_message","content":[{"type":"input_image","image_url":"https://example.com"}]}),
    ] {
        assert!(
            plan(&app_state(senders()), &json!({"input":[item]})).is_err(),
            "{item}"
        );
    }
}
