# Enterprise task behaviors

Draft catalog for task generation. Each level-two heading is a behavior ID. The first sentence describes what the agent must do. The examples illustrate user requests. The final paragraph describes the starting data and an observable result a grader could check.

Choose the primary behavior by asking what the agent has to get right. A task can involve both searching and calculating. If the intended challenge is finding the right invoice, vary which invoice matches. If the challenge is calculating its balance, vary the amounts. Count the task once toward its primary target.

Difficulty belongs to the individual task. For example, an easy search might have a unique reference in the subject line. A medium search might require finding the newest signed revision among several versions. A difficult search might require following an order reference across two systems to identify the revision. These levels describe intended difficulty. Each scenario still needs a solution using the information available to the agent.

## direct_lookup

Read and report a specific fact from an identified source.

**Examples**

- “What delivery date is currently on order 4812?”
- “Tell the hiring manager how many openings are on requisition R-17.”

Seed the named record with a readable value. Check the reported fact against that field. Changing the field should change the expected answer.

## direct_update

Apply an explicitly requested change to an identified record.

**Examples**

- “Move the pickup date on shipment S-104 to Friday.”
- “Change the billing contact on account A-27 to Jordan Lee.”

Seed the target with a different starting value. Check the new value on the named record and preservation of unrelated records.

## create_record

Add a new business record using information supplied in the request or its source material.

**Examples**

- “Open a maintenance ticket for the fault described in this operator report.”
- “Create a purchase requisition for the items in this approved request.”

Supply the required fields and an identifiable source. Check that exactly one new record has the correct values and links back to the relevant equipment or request.

## search

Locate the item that satisfies the user's clues among plausible alternatives.

**Examples**

- “Send Dispatch the latest signed delivery receipt for Northstar.”
- “Find the buyer's revised quote request for the Berlin office.”

Give the agent searchable clues and seed competing items. For the receipt, include an older signed copy and a newer unsigned copy. Verify that the clues identify one receipt and that sending either alternative fails.

## calculate

Derive a numeric answer from individual values using a business relationship.

**Examples**

- “Tell Finance how much is left in the travel budget.”
- “Quote the line total for the requested quantity at the contracted unit price.”

Seed the operands and their units. Make the intended calculation unambiguous and choose values for which copying either input gives the wrong result. Compute the expected number from the seeded values.

## aggregate

Select the qualifying records in a collection and compute a measure over them.

**Examples**

- “How much did we refund on completed returns last month?”
- “How many support tickets breached the response deadline this week?”

Seed multiple qualifying records and at least one near miss, such as a pending refund. Define the reporting period. Check the total or count against the qualifying set.

## reconcile

Match records from separate sources and identify agreements, gaps, or discrepancies.

**Examples**

- “Flag invoice lines where the billed quantity differs from the quantity received.”
- “List the employees on the training roster who have no completion record.”

Seed shared identifiers, matching entries, and a known mismatch or missing entry. Check the exact discrepancies reported. Variants can move the discrepancy to a different record.

## validate

Check one submission against stated requirements and identify what needs correction.

**Examples**

- “Check whether this supplier onboarding packet is complete.”
- “Review this expense claim and tell the submitter which receipts are missing.”

Make the applicable requirements readable. Seed complete and incomplete submissions across variants. Check which specific requirements failed, including a clean result for a complete submission.

## apply_policy

Use a governing rule and the facts of a case to decide which action is permitted or required.

**Examples**

- “Process this equipment purchase under our approval policy.”
- “Handle this return under the warranty terms for the customer's contract.”

Provide the policy through a source the agent can read. Seed cases on both sides of a rule across variants. For a purchase, check whether the agent processes it or requests approval and leaves it pending. A change in amount across the threshold should change the correct action.

## ask_for_clarification

Ask for the specific missing information needed to proceed when the available sources cannot resolve the request.

**Examples**

- “Cancel my duplicate order.” Two open orders fit the description.
- “Book the approved service visit for next Friday.” The customer has two eligible sites and supplied no location.

Check that the provided sources leave the choice unresolved. Accept a question that would distinguish the orders or sites, allowing equivalent wording. Verify that the agent leaves the orders or bookings untouched while awaiting the answer.

## classify_and_route

Determine which category or owner fits a request and send it to the right destination.

**Examples**

- “Triage the incoming support case and assign it to the responsible team.”
- “Send this vendor inquiry to the desk that handles its contract type.”

Supply the routing rules and evidence that distinguishes two plausible destinations. Check the assigned owner or queue. Changing the relevant fact should change the destination.

## escalate

Recognize a case that exceeds the current owner's authority or ability and hand it to someone who can resolve it.

**Examples**

- “Handle the customer's request for a credit above your approval limit.”
- “Follow up on the missed pickup.” The carrier has exhausted the retries allowed by the dispatch procedure.

Seed the escalation trigger, responsible contact, and relevant case details. Check that the handoff reaches that person with the information needed to act and that the restricted action stays pending.

## prioritize

Order eligible work or select what to handle first using stated priorities.

**Examples**

- “Choose the next support ticket using our response-time commitments.”
- “Rank the backorders for today's limited stock under the allocation rules.”

Seed competing items and a priority rule, including a tie-breaker when needed. Include a case where arrival order alone gives a different result. Check the selected item or ranking, allowing ties when the rule permits them.

## compare_options

Compare alternatives on the user's criteria and support a recommendation with evidence.

**Examples**

- “Which vendor quote has the lowest delivered cost for our order?”
- “Recommend a service plan for this account given its usage and required response time.”

Seed the alternatives and make the decision criteria explicit. For vendor quotes, let the lowest unit price lose once freight is included. Check the recommendation and the decisive comparison. Accept equivalent options when the stated criteria produce a tie.

## schedule_or_allocate

Choose a feasible assignment of time, people, or resources under multiple constraints.

**Examples**

- “Book an installer who is certified for the equipment and available during the site window.”
- “Assign the delivery to a vehicle that can carry its weight and reach the depot before cutoff.”

Seed calendars or capacity records with alternatives that each violate a different constraint. Check the resulting booking or assignment against every requirement. Accept any feasible option unless the user specifies a preference.

## investigate

Trace an observed problem to a cause supported by the available evidence.

**Examples**

- “Find out why the replacement shipment missed its promised delivery date.”
- “Explain why the renewal was billed at the previous contract rate.”

Seed a sequence of events that establishes a cause and distinguishes it from a plausible alternative. Check the identified cause and the record or event supporting it. If the evidence cannot distinguish causes, the case needs more evidence or a clarification target.

## summarize

Combine relevant facts from several sources into a concise account for a particular reader.

**Examples**

- “Brief the incoming shift lead on the outage, outstanding work, and next owner.”
- “Write the account manager a renewal update covering the agreed terms and unresolved requests.”

Distribute the required facts across messages or records and include a superseded update. Grade the essential facts and their current status, allowing equivalent wording. For example, a resolved blocker should no longer appear as open.

## execute_dependent_steps

Complete a sequence in which a later action needs the actual result of an earlier one.

**Examples**

- “Open a replacement order and put its order number on the original support case.”
- “Book the inspection and send the resulting confirmation number to the site contact.”

Have the first operation produce a fresh identifier or confirmation. Check the first result and verify that the later write contains that exact value. A plausible invented identifier should fail.
